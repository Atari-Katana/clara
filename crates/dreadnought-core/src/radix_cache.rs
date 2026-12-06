//! RadixAttention-style prefix cache operating on page-aligned token blocks.

use crate::kv_cache::{PageCodec, PageId, PagedKvPool};

/// Arena handle identifying a node in [`RadixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

/// Result of querying [`RadixCache::match_prefix`].
#[derive(Debug, Clone)]
pub struct PrefixMatch {
    pub matched_tokens: usize,
    pub matched_pages: Vec<PageId>,
    pub last_node: NodeId,
}

#[derive(Debug, Clone)]
struct RadixNode {
    parent: Option<NodeId>,
    children: Vec<NodeId>,
    tokens: Vec<u32>,
    pages: Vec<PageId>,
    lock_ref: usize,
    last_access: u64,
    alive: bool,
}

/// Radix tree mapping page-aligned token prefixes to shared [`PageId`] handles.
#[derive(Debug, Clone)]
pub struct RadixCache {
    page_size: usize,
    nodes: Vec<RadixNode>,
    tick: u64,
    cached_pages: usize,
    prefix_hits: usize,
    prefix_lookups: usize,
}

impl RadixCache {
    /// Creates an empty `RadixCache` aligned to `page_size` tokens per page.
    pub fn new(page_size: usize) -> Self {
        assert!(page_size > 0, "page_size must be > 0");
        let root = RadixNode {
            parent: None,
            children: Vec::new(),
            tokens: Vec::new(),
            pages: Vec::new(),
            lock_ref: 0,
            last_access: 0,
            alive: true,
        };
        Self {
            page_size,
            nodes: vec![root],
            tick: 1,
            cached_pages: 0,
            prefix_hits: 0,
            prefix_lookups: 0,
        }
    }

    /// Number of page handles currently retained by the radix tree.
    pub fn cached_pages(&self) -> usize {
        self.cached_pages
    }

    /// Number of prefix lookups that matched at least one page.
    pub fn prefix_hits(&self) -> usize {
        self.prefix_hits
    }

    /// Total number of prefix lookups performed.
    pub fn prefix_lookups(&self) -> usize {
        self.prefix_lookups
    }

    fn next_tick(&mut self) -> u64 {
        let t = self.tick;
        self.tick += 1;
        t
    }

    /// Finds the longest page-aligned prefix match for `tokens`, splitting edges if needed.
    pub fn match_prefix(&mut self, tokens: &[u32]) -> PrefixMatch {
        self.match_prefix_inner(tokens, true)
    }

    pub(crate) fn match_prefix_without_stats(&mut self, tokens: &[u32]) -> PrefixMatch {
        self.match_prefix_inner(tokens, false)
    }

    pub(crate) fn record_lookup(&mut self, hit: bool) {
        self.prefix_lookups += 1;
        if hit {
            self.prefix_hits += 1;
        }
    }

    fn match_prefix_inner(&mut self, tokens: &[u32], record_stats: bool) -> PrefixMatch {
        let full_blocks = tokens.len() / self.page_size;
        let aligned = &tokens[..full_blocks * self.page_size];

        let now = self.next_tick();
        let mut curr = NodeId(0);
        self.nodes[curr.0].last_access = now;
        let mut matched_pages = Vec::new();
        let mut offset = 0usize;

        while offset < aligned.len() {
            let rem = &aligned[offset..];
            let child_match = self.find_matching_child(curr, rem);
            let Some((child_id, common_blocks)) = child_match else {
                break;
            };
            let child_blocks = self.nodes[child_id.0].pages.len();
            if common_blocks < child_blocks {
                // Split edge at `common_blocks` so `last_node` marks the exact match boundary.
                let new_parent = self.split_node(child_id, common_blocks, now);
                matched_pages.extend_from_slice(&self.nodes[new_parent.0].pages);
                curr = new_parent;
                offset += common_blocks * self.page_size;
                break;
            }
            self.nodes[child_id.0].last_access = now;
            matched_pages.extend_from_slice(&self.nodes[child_id.0].pages);
            curr = child_id;
            offset += child_blocks * self.page_size;
        }

        if record_stats {
            self.record_lookup(offset > 0);
        }

        PrefixMatch {
            matched_tokens: offset,
            matched_pages,
            last_node: curr,
        }
    }

    /// Inserts all complete `page_size` blocks from `(tokens, pages)` into the radix tree.
    pub fn insert<C: PageCodec>(
        &mut self,
        tokens: &[u32],
        pages: &[PageId],
        pool: &mut PagedKvPool<C>,
    ) -> NodeId {
        let num_blocks = (tokens.len() / self.page_size).min(pages.len());
        if num_blocks == 0 {
            return NodeId(0);
        }
        let aligned_tokens = &tokens[..num_blocks * self.page_size];
        let aligned_pages = &pages[..num_blocks];

        let now = self.next_tick();
        let mut curr = NodeId(0);
        self.nodes[curr.0].last_access = now;
        let mut block_offset = 0usize;

        while block_offset < num_blocks {
            let rem_tokens = &aligned_tokens[block_offset * self.page_size..];
            let child_match = self.find_matching_child(curr, rem_tokens);
            let Some((child_id, common_blocks)) = child_match else {
                // Insert new leaf with the remaining tail blocks.
                let new_tokens = rem_tokens.to_vec();
                let new_pages = aligned_pages[block_offset..].to_vec();
                for &pid in &new_pages {
                    let _ = pool.inc_ref(pid);
                }
                self.cached_pages += new_pages.len();
                let leaf = self.alloc_node(Some(curr), new_tokens, new_pages, now);
                self.nodes[curr.0].children.push(leaf);
                return leaf;
            };

            let child_blocks = self.nodes[child_id.0].pages.len();
            if common_blocks < child_blocks {
                let split_parent = self.split_node(child_id, common_blocks, now);
                curr = split_parent;
                block_offset += common_blocks;
            } else {
                self.nodes[child_id.0].last_access = now;
                curr = child_id;
                block_offset += child_blocks;
            }
        }

        curr
    }

    /// Locks `node` and all its ancestors against LRU eviction.
    pub fn inc_lock_ref(&mut self, mut node: NodeId) {
        loop {
            if !self.nodes[node.0].alive {
                break;
            }
            self.nodes[node.0].lock_ref += 1;
            match self.nodes[node.0].parent {
                Some(p) => node = p,
                None => break,
            }
        }
    }

    /// Unlocks `node` and all its ancestors.
    pub fn dec_lock_ref(&mut self, mut node: NodeId) {
        loop {
            if !self.nodes[node.0].alive {
                break;
            }
            if self.nodes[node.0].lock_ref > 0 {
                self.nodes[node.0].lock_ref -= 1;
            }
            match self.nodes[node.0].parent {
                Some(p) => node = p,
                None => break,
            }
        }
    }

    /// Evicts unlocked leaf nodes in LRU order until at least `needed_pages` are freed.
    pub fn evict<C: PageCodec>(
        &mut self,
        needed_pages: usize,
        pool: &mut PagedKvPool<C>,
    ) -> usize {
        let mut freed = 0usize;
        while freed < needed_pages {
            let mut best_leaf: Option<(NodeId, u64)> = None;
            for (idx, node) in self.nodes.iter().enumerate() {
                if idx == 0 || !node.alive {
                    continue;
                }
                if node.children.is_empty() && node.lock_ref == 0 {
                    match best_leaf {
                        None => best_leaf = Some((NodeId(idx), node.last_access)),
                        Some((_, best_tick)) if node.last_access < best_tick => {
                            best_leaf = Some((NodeId(idx), node.last_access));
                        }
                        _ => {}
                    }
                }
            }
            let Some((leaf_id, _)) = best_leaf else {
                break;
            };
            let parent_id = self.nodes[leaf_id.0].parent;
            let pages = std::mem::take(&mut self.nodes[leaf_id.0].pages);
            self.nodes[leaf_id.0].tokens.clear();
            self.nodes[leaf_id.0].alive = false;
            if let Some(p) = parent_id {
                self.nodes[p.0].children.retain(|&c| c != leaf_id);
            }
            self.cached_pages -= pages.len();
            for pid in pages {
                let free_before = pool.free_pages();
                let _ = pool.dec_ref(pid);
                freed += pool.free_pages().saturating_sub(free_before);
            }
        }
        freed
    }

    fn alloc_node(
        &mut self,
        parent: Option<NodeId>,
        tokens: Vec<u32>,
        pages: Vec<PageId>,
        last_access: u64,
    ) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(RadixNode {
            parent,
            children: Vec::new(),
            tokens,
            pages,
            lock_ref: 0,
            last_access,
            alive: true,
        });
        id
    }

    fn find_matching_child(&self, parent: NodeId, rem_tokens: &[u32]) -> Option<(NodeId, usize)> {
        if rem_tokens.len() < self.page_size {
            return None;
        }
        for &child_id in &self.nodes[parent.0].children {
            let child = &self.nodes[child_id.0];
            let max_blocks = (child.tokens.len().min(rem_tokens.len())) / self.page_size;
            let mut common_blocks = 0usize;
            while common_blocks < max_blocks {
                let start = common_blocks * self.page_size;
                let end = start + self.page_size;
                if child.tokens[start..end] != rem_tokens[start..end] {
                    break;
                }
                common_blocks += 1;
            }
            if common_blocks > 0 {
                return Some((child_id, common_blocks));
            }
        }
        None
    }

    fn split_node(&mut self, child_id: NodeId, split_blocks: usize, now: u64) -> NodeId {
        let split_tok = split_blocks * self.page_size;
        let parent_id = self.nodes[child_id.0].parent;
        let child_lock = self.nodes[child_id.0].lock_ref;

        let prefix_tokens = self.nodes[child_id.0].tokens[..split_tok].to_vec();
        let suffix_tokens = self.nodes[child_id.0].tokens[split_tok..].to_vec();
        let prefix_pages = self.nodes[child_id.0].pages[..split_blocks].to_vec();
        let suffix_pages = self.nodes[child_id.0].pages[split_blocks..].to_vec();

        let mid_id = NodeId(self.nodes.len());
        self.nodes.push(RadixNode {
            parent: parent_id,
            children: vec![child_id],
            tokens: prefix_tokens,
            pages: prefix_pages,
            lock_ref: child_lock,
            last_access: now,
            alive: true,
        });

        self.nodes[child_id.0].parent = Some(mid_id);
        self.nodes[child_id.0].tokens = suffix_tokens;
        self.nodes[child_id.0].pages = suffix_pages;

        if let Some(p) = parent_id {
            for c in &mut self.nodes[p.0].children {
                if *c == child_id {
                    *c = mid_id;
                    break;
                }
            }
        }

        mid_id
    }
}

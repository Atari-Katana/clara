use gpui::{div, prelude::*, px, rgb, Div, Rgba, SharedString, Stateful};

pub const BG_BASE: u32 = 0x0f1218;
pub const BG_SIDEBAR: u32 = 0x151923;
pub const BG_SURFACE: u32 = 0x1b2130;
pub const BG_ELEVATED: u32 = 0x222a3d;
pub const BG_INPUT: u32 = 0x121620;
pub const BORDER: u32 = 0x2d374d;
pub const ACCENT: u32 = 0x5c7cfa;
pub const ACCENT_HOVER: u32 = 0x748ffc;
pub const SUCCESS: u32 = 0x2f9e44;
pub const WARNING: u32 = 0xe67700;
pub const DANGER: u32 = 0xe03131;
pub const TEXT_PRIMARY: u32 = 0xf1f3f5;
pub const TEXT_SECONDARY: u32 = 0xb8c0d4;
pub const TEXT_MUTED: u32 = 0x7b859e;

pub fn c(hex: u32) -> Rgba {
    rgb(hex)
}

pub fn panel_card() -> Div {
    div()
        .bg(c(BG_SURFACE))
        .border_1()
        .border_color(c(BORDER))
        .rounded_md()
        .p_3()
}

pub fn section_heading(title: impl Into<SharedString>) -> Div {
    div()
        .text_sm()
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .text_color(c(TEXT_PRIMARY))
        .child(title.into())
}

pub fn badge(label: impl Into<SharedString>, bg_hex: u32) -> Div {
    div()
        .px_2()
        .py(px(2.0))
        .rounded_sm()
        .bg(c(bg_hex))
        .text_xs()
        .font_weight(gpui::FontWeight::MEDIUM)
        .text_color(c(TEXT_PRIMARY))
        .child(label.into())
}

pub fn action_button(
    id: impl Into<gpui::ElementId>,
    label: impl Into<SharedString>,
    primary: bool,
) -> Stateful<Div> {
    let base_bg = if primary { ACCENT } else { BG_ELEVATED };
    let hover_bg = if primary { ACCENT_HOVER } else { BORDER };
    div()
        .id(id)
        .px_3()
        .py(px(6.0))
        .rounded_md()
        .bg(c(base_bg))
        .border_1()
        .border_color(c(if primary { ACCENT } else { BORDER }))
        .text_sm()
        .font_weight(gpui::FontWeight::MEDIUM)
        .text_color(c(TEXT_PRIMARY))
        .cursor_pointer()
        .hover(move |s| s.bg(c(hover_bg)))
        .child(label.into())
}

pub fn danger_button(
    id: impl Into<gpui::ElementId>,
    label: impl Into<SharedString>,
) -> Stateful<Div> {
    div()
        .id(id)
        .px_2()
        .py(px(4.0))
        .rounded_sm()
        .bg(c(DANGER))
        .text_xs()
        .font_weight(gpui::FontWeight::MEDIUM)
        .text_color(c(TEXT_PRIMARY))
        .cursor_pointer()
        .hover(|s| s.opacity(0.85))
        .child(label.into())
}

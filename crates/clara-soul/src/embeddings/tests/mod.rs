mod http_tests;
mod provider_tests;

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;

#[derive(Debug)]
pub(super) struct CapturedHttpRequest {
    pub(super) request_line: String,
    pub(super) headers: String,
    pub(super) body: String,
}

pub(super) fn spawn_mock_http_server(
    responses: Vec<(&'static str, String)>,
) -> (String, thread::JoinHandle<Vec<CapturedHttpRequest>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let addr = listener.local_addr().expect("mock local_addr");
    let base_url = format!("http://{addr}");

    let handle = thread::spawn(move || {
        let mut captured = Vec::with_capacity(responses.len());
        for (status_line, body) in responses {
            let (mut stream, _) = listener.accept().expect("accept client");
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut header_end = None;
            let mut content_length = 0usize;

            loop {
                let n = stream.read(&mut tmp).expect("read request");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let end = pos + 4;
                        header_end = Some(end);
                        let hdr_str = String::from_utf8_lossy(&buf[..end]);
                        for line in hdr_str.lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    content_length = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(end) = header_end {
                    if buf.len() >= end + content_length {
                        break;
                    }
                }
            }

            let end = header_end.unwrap_or(buf.len());
            let hdr_str = String::from_utf8_lossy(&buf[..end]).to_string();
            let request_line = hdr_str.lines().next().unwrap_or("").to_string();
            let req_body =
                String::from_utf8_lossy(&buf[end..(end + content_length).min(buf.len())])
                    .to_string();
            captured.push(CapturedHttpRequest {
                request_line,
                headers: hdr_str,
                body: req_body,
            });

            let resp = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).expect("write response");
            stream.flush().expect("flush response");
        }
        captured
    });

    (base_url, handle)
}

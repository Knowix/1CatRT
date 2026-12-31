// SPDX-License-Identifier: Apache-2.0
//! Minimal HTTP/1.1 client over a plain TCP socket (one request per connection, no buffering delay).
use crate::Res;
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

struct Reply {
    status: u32,
    chunked: bool,
    len: Option<usize>,
    r: BufReader<TcpStream>,
}

fn send(addr: &str, path: &str, body: &Value) -> Res<Reply> {
    let e = |x: std::io::Error| format!("{addr}{path}: {x}");
    let mut s = TcpStream::connect(addr).map_err(e)?;
    s.set_nodelay(true).map_err(e)?;
    s.set_read_timeout(Some(Duration::from_secs(300)))
        .map_err(e)?;
    let b = body.to_string();
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nAccept: */*\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
        b.len()
    );
    s.write_all((head + &b).as_bytes()).map_err(e)?;
    let mut r = BufReader::new(s);
    let mut l = String::new();
    r.read_line(&mut l).map_err(e)?;
    let status = l
        .split(' ')
        .nth(1)
        .and_then(|c| c.parse().ok())
        .ok_or(format!("bad status line {l:?}"))?;
    let (mut chunked, mut len) = (false, None);
    loop {
        l.clear();
        r.read_line(&mut l).map_err(e)?;
        let h = l.trim().to_ascii_lowercase();
        if h.is_empty() {
            break;
        }
        chunked |= h.starts_with("transfer-encoding:") && h.contains("chunked");
        if let Some(v) = h.strip_prefix("content-length:") {
            len = v.trim().parse().ok();
        }
    }
    Ok(Reply {
        status,
        chunked,
        len,
        r,
    })
}

impl Reply {
    /// Next piece of the body, or None at the end.
    fn piece(&mut self) -> Res<Option<Vec<u8>>> {
        let e = |x: std::io::Error| x.to_string();
        if self.chunked {
            let mut l = String::new();
            if self.r.read_line(&mut l).map_err(e)? == 0 {
                return Err("connection closed inside a chunked body".into());
            }
            let n = usize::from_str_radix(l.trim().split(';').next().unwrap_or(""), 16)
                .map_err(|x| format!("chunk size {l:?}: {x}"))?;
            let mut b = vec![0; n + 2];
            self.r.read_exact(&mut b).map_err(e)?;
            b.truncate(n);
            return Ok((n > 0).then_some(b));
        }
        if self.len == Some(0) {
            return Ok(None);
        }
        let b = self.r.fill_buf().map_err(e)?.to_vec();
        self.r.consume(b.len());
        if let Some(n) = &mut self.len {
            *n = n.saturating_sub(b.len());
        }
        Ok((!b.is_empty()).then_some(b))
    }

    fn rest(&mut self) -> Res<String> {
        let mut all = Vec::new();
        while let Some(b) = self.piece()? {
            all.extend(b);
        }
        Ok(String::from_utf8_lossy(&all).into_owned())
    }
}

pub fn post_json(addr: &str, path: &str, body: &Value) -> Res<Value> {
    let mut r = send(addr, path, body)?;
    let s = r.rest()?;
    if r.status != 200 {
        return Err(format!("HTTP {}: {s}", r.status));
    }
    serde_json::from_str(&s).map_err(|e| format!("{e}: {s:.200}"))
}

pub fn post_sse(addr: &str, path: &str, body: &Value, mut on: impl FnMut(&Value)) -> Res<()> {
    let mut r = send(addr, path, body)?;
    if r.status != 200 {
        let s = r.rest()?;
        return Err(format!("HTTP {}: {s}", r.status));
    }
    let mut buf = Vec::new();
    while let Some(b) = r.piece()? {
        buf.extend(b);
        while let Some(i) = buf.iter().position(|&c| c == b'\n') {
            let l: Vec<u8> = buf.drain(..=i).collect();
            let l = String::from_utf8_lossy(&l);
            let Some(d) = l.trim().strip_prefix("data:") else {
                continue;
            };
            if d.trim() == "[DONE]" {
                return Ok(());
            }
            on(&serde_json::from_str(d.trim()).map_err(|e| format!("SSE {e}: {d}"))?);
        }
    }
    Err("stream ended without [DONE]".into())
}

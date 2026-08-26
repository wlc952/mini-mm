//! Unified byte-source loading, mirroring sglang-mm's `common/fetch.rs`:
//! one function that accepts a data URI, an http(s) URL, or a local path.

/// Load raw bytes from any supported source:
/// - `data:<mime>;base64,<payload>` — inline base64 data URI
/// - `http://` / `https://` — fetched with ureq (rustls; no system OpenSSL)
/// - anything else — treated as a local file path
pub fn load_bytes(source: &str) -> Result<Vec<u8>, String> {
    if let Some(rest) = source.strip_prefix("data:") {
        return decode_data_uri(rest);
    }
    if source.starts_with("http://") || source.starts_with("https://") {
        return fetch_url(source);
    }
    std::fs::read(source).map_err(|e| format!("read {source}: {e}"))
}

fn decode_data_uri(rest: &str) -> Result<Vec<u8>, String> {
    use base64::Engine;
    let payload = rest
        .split_once(',')
        .map(|(_, p)| p)
        .ok_or_else(|| "data URI without ',' separator".to_string())?;
    base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|e| format!("data URI base64: {e}"))
}

fn fetch_url(url: &str) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut buf = Vec::new();
    ureq::get(url)
        .timeout(std::time::Duration::from_secs(30))
        .call()
        .map_err(|e| format!("fetch {url}: {e}"))?
        .into_reader()
        .read_to_end(&mut buf)
        .map_err(|e| format!("fetch {url}: body read: {e}"))?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::load_bytes;

    #[test]
    fn decodes_data_uri() {
        // "hello" in base64
        let bytes = load_bytes("data:text/plain;base64,aGVsbG8=").unwrap();
        assert_eq!(bytes, b"hello");
    }

    #[test]
    fn reads_local_file() {
        let dir = std::env::temp_dir().join("mini_mm_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bytes.bin");
        std::fs::write(&path, [1u8, 2, 3]).unwrap();
        assert_eq!(load_bytes(path.to_str().unwrap()).unwrap(), [1, 2, 3]);
    }

    #[test]
    fn missing_file_errors_cleanly() {
        assert!(load_bytes("/nonexistent/mini-mm-test/nope.bin").is_err());
    }
}

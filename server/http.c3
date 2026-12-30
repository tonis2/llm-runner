module server::http;

import grpc::transport;
import std::core::mem;
import std::io;
import std::net;
import std::time;
import std::time::clock;

excuse BAD_REQUEST, REQUEST_TOO_LARGE, READ_ERROR, WRITE_ERROR, TIMEOUT;

const usz MAX_HEADER_BYTES = 16 * 1024;          // 16 KiB headers cap
const usz MAX_BODY_BYTES   = 512 * 1024 * 1024;  // 512 MiB body cap (a clip of base64 frames fits)

<* Parsed HTTP/1.1 request; string fields slice into `_buf`. *>
struct HttpRequest
{
	String method;
	String path;
	String query;
	String content_type;
	String authorization;
	char[] body;
	char[] _buf;
}

<* Free request buffers allocated on `mem`. *>
fn void HttpRequest.free(&self)
{
	self.free_with(mem);
}

<*
 Free request buffers allocated on `allocator`.

 @param [&inout] allocator : "Allocator that created `_buf` and `body`"
*>
fn void HttpRequest.free_with(&self, Allocator allocator)
{
	if (self._buf.len > 0) alloc::free(allocator, self._buf.ptr);
	if (self.body.len > 0) alloc::free(allocator, self.body.ptr);
	*self = {};
}

fn bool header_matches(String line, String lower_name) @local
{
	if (line.len < lower_name.len) return false;
	for (usz i = 0; i < lower_name.len; i++)
	{
		char a = line[i];
		if (a >= 'A' && a <= 'Z') a = (char)(a + 32);
		if (a != lower_name[i]) return false;
	}
	return true;
}

fn String trim_lws(String s) @local
{
	usz start = 0;
	while (start < s.len && (s[start] == ' ' || s[start] == '\t')) start++;
	usz end = s.len;
	while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t')) end--;
	return s[start:end - start];
}

struct ParsedHeaders @local
{
	String method;
	String path;
	String query;
	String content_type;
	String authorization;
	usz content_length;
}

fn ParsedHeaders? parse_headers(char[] hbuf, usz hdr_end) @local
{
	// hdr_end points at the first \r of \r\n\r\n, so hdr_end + 1 keeps the last CRLF.
	String headers_view = (String)hbuf[..hdr_end + 1];

	usz sp1 = 0;
	bool sp1_found = false;
	for (usz i = 0; i < headers_view.len; i++)
	{
		if (headers_view[i] == ' ') { sp1 = i; sp1_found = true; break; }
	}
	if (!sp1_found || sp1 == 0) return BAD_REQUEST~;

	usz sp2 = 0;
	bool sp2_found = false;
	for (usz i = sp1 + 1; i < headers_view.len; i++)
	{
		if (headers_view[i] == ' ') { sp2 = i; sp2_found = true; break; }
	}
	if (!sp2_found || sp2 <= sp1 + 1) return BAD_REQUEST~;

	usz line_end = 0;
	bool line_end_found = false;
	for (usz i = sp2 + 1; i + 1 < headers_view.len; i++)
	{
		if (headers_view[i] == '\r' && headers_view[i + 1] == '\n')
		{
			line_end = i;
			line_end_found = true;
			break;
		}
	}
	if (!line_end_found) return BAD_REQUEST~;

	ParsedHeaders out;
	out.method = headers_view[..sp1 - 1];
	String target = headers_view[sp1 + 1..sp2 - 1];
	out.path = target;
	for (usz i = 0; i < target.len; i++)
	{
		if (target[i] == '?')
		{
			out.path = target[:i];
			out.query = target[i + 1..];
			break;
		}
	}

	usz cursor = line_end + 2;
	while (cursor + 2 <= headers_view.len)
	{
		usz le = cursor;
		for (usz i = cursor; i + 1 < headers_view.len; i++)
		{
			if (headers_view[i] == '\r' && headers_view[i + 1] == '\n') { le = i; break; }
		}
		if (le == cursor) break;

		String hline = headers_view[cursor..le - 1];
		switch
		{
			case header_matches(hline, "content-length:"):
				String val_str = trim_lws(hline[15..]);
				usz val = 0;
				foreach (c : val_str)
				{
					if (c < '0' || c > '9') return BAD_REQUEST~;
					if (val > (MAX_BODY_BYTES - (usz)(c - '0')) / 10) return REQUEST_TOO_LARGE~;
					val = val * 10 + (usz)(c - '0');
				}
				out.content_length = val;
			case header_matches(hline, "content-type:"):
				out.content_type = trim_lws(hline[13..]);
			case header_matches(hline, "authorization:"):
				out.authorization = trim_lws(hline[14..]);
		}
		cursor = le + 2;
	}
	return out;
}

fn usz? find_header_end(char[] hbuf, usz n, usz r) @local
{
	usz scan_start = n - r;
	if (scan_start >= 3) scan_start -= 3;
	for (usz i = scan_start; i + 4 <= n; i++)
	{
		if (hbuf[i] == '\r' && hbuf[i + 1] == '\n' && hbuf[i + 2] == '\r' && hbuf[i + 3] == '\n')
		{
			return i;
		}
	}
	return BAD_REQUEST~;
}

<*
 Read one full HTTP/1.1 request from a blocking socket. Caller must call `.free()`.

 @param [&inout] sock : "Connected blocking socket"

 @return "Parsed request owning its buffers on `mem`"
 @return? BAD_REQUEST, REQUEST_TOO_LARGE, READ_ERROR
*>
fn HttpRequest? read_request(net::Socket* sock)
{
	usz cap = 4096;
	char[] hbuf = mem::new_array(char, (sz)cap);
	defer catch mem::free(hbuf);
	usz n = 0;
	usz hdr_end = 0;
	while (true)
	{
		if (n == cap)
		{
			if (cap >= MAX_HEADER_BYTES) return REQUEST_TOO_LARGE~;
			usz new_cap = cap * 2 < MAX_HEADER_BYTES ? cap * 2 : MAX_HEADER_BYTES;
			char[] grown = mem::new_array(char, (sz)new_cap);
			mem::copy(grown.ptr, hbuf.ptr, (sz)n);
			mem::free(hbuf);
			hbuf = grown;
			cap = new_cap;
		}
		sz? got = sock.read(hbuf[n..cap - 1]);
		if (catch got) return READ_ERROR~;
		if (got <= 0) return READ_ERROR~;
		usz r = (usz)got;
		n += r;
		if (try end = find_header_end(hbuf, n, r))
		{
			hdr_end = end;
			break;
		}
	}

	ParsedHeaders ph = parse_headers(hbuf, hdr_end)!;
	if (ph.content_length > MAX_BODY_BYTES) return REQUEST_TOO_LARGE~;

	usz body_in_hbuf = n - (hdr_end + 4);
	char[] body = {};
	if (ph.content_length > 0)
	{
		body = mem::new_array(char, (sz)ph.content_length);
		defer catch mem::free(body);
		usz copied = body_in_hbuf < ph.content_length ? body_in_hbuf : ph.content_length;
		if (copied > 0) mem::copy(body.ptr, &hbuf[hdr_end + 4], (sz)copied);
		usz offset = copied;
		while (offset < ph.content_length)
		{
			sz? got = sock.read(body[offset..ph.content_length - 1]);
			if (catch got) return READ_ERROR~;
			if (got <= 0) return READ_ERROR~;
			offset += (usz)got;
		}
	}

	return (HttpRequest){
		.method = ph.method,
		.path = ph.path,
		.query = ph.query,
		.content_type = ph.content_type,
		.authorization = ph.authorization,
		.body = body,
		._buf = hbuf,
	};
}

<*
 Read at least one byte from a non-blocking Transport, waiting up to `timeout_ms`.

 @param t : "Non-blocking TCP or TLS transport"
 @param [out] buf : "Destination buffer"
 @param timeout_ms : "Read deadline in milliseconds"

 @return "Number of bytes read (> 0)"
 @return? READ_ERROR, TIMEOUT
*>
fn sz? transport_read_wait(transport::Transport t, char[] buf, long timeout_ms)
{
	Clock started = clock::now();
	while (true)
	{
		sz? n = t.read(buf);
		if (try n) return n;
		fault err = @catch(n);
		if (err != transport::WOULD_BLOCK) return READ_ERROR~;
		long remain = timeout_ms - started.to_now().to_ms();
		if (remain <= 0) return TIMEOUT~;
		long wait = remain > 100 ? 100 : remain;
		if (catch p = t.poll(false, wait)) return READ_ERROR~;
	}
}

<*
 Write all bytes in `data` to a non-blocking Transport within `timeout_ms`.

 @param t : "Non-blocking TCP or TLS transport"
 @param [in] data : "Bytes to write"
 @param timeout_ms : "Write deadline in milliseconds"

 @return? WRITE_ERROR, TIMEOUT
*>
fn void? transport_write_all(transport::Transport t, char[] data, long timeout_ms)
{
	Clock started = clock::now();
	usz off = 0;
	while (off < data.len)
	{
		sz? n = t.write(data[off..]);
		if (try n)
		{
			if (n <= 0) return WRITE_ERROR~;
			off += (usz)n;
			continue;
		}
		fault err = @catch(n);
		if (err != transport::WOULD_BLOCK) return WRITE_ERROR~;
		long remain = timeout_ms - started.to_now().to_ms();
		if (remain <= 0) return TIMEOUT~;
		long wait = remain > 100 ? 100 : remain;
		if (catch p = t.poll(true, wait)) return WRITE_ERROR~;
	}
}

<*
 Read one full HTTP/1.1 request from a non-blocking Transport. Caller frees with `free_with(allocator)`.

 @param t : "Connected TCP or TLS transport"
 @param [&inout] allocator : "Allocator owning `_buf` and `body`"
 @param timeout_ms : "Total request read timeout in milliseconds"

 @return "Parsed HTTP/1.1 request"
 @return? BAD_REQUEST, REQUEST_TOO_LARGE, READ_ERROR, TIMEOUT
*>
fn HttpRequest? read_request_transport(transport::Transport t, Allocator allocator = mem, long timeout_ms = 60_000)
{
	Clock started = clock::now();
	usz cap = 4096;
	char[] hbuf = alloc::new_array(allocator, char, (sz)cap);
	defer catch alloc::free(allocator, hbuf.ptr);
	usz n = 0;
	usz hdr_end = 0;
	while (true)
	{
		if (n == cap)
		{
			if (cap >= MAX_HEADER_BYTES) return REQUEST_TOO_LARGE~;
			usz new_cap = cap * 2 < MAX_HEADER_BYTES ? cap * 2 : MAX_HEADER_BYTES;
			char[] grown = alloc::new_array(allocator, char, (sz)new_cap);
			mem::copy(grown.ptr, hbuf.ptr, (sz)n);
			alloc::free(allocator, hbuf.ptr);
			hbuf = grown;
			cap = new_cap;
		}
		long remain = timeout_ms - started.to_now().to_ms();
		if (remain <= 0) return TIMEOUT~;
		sz got = transport_read_wait(t, hbuf[n..cap - 1], remain)!;
		if (got <= 0) return READ_ERROR~;
		usz r = (usz)got;
		n += r;
		if (try end = find_header_end(hbuf, n, r))
		{
			hdr_end = end;
			break;
		}
	}

	ParsedHeaders ph = parse_headers(hbuf, hdr_end)!;
	if (ph.content_length > MAX_BODY_BYTES) return REQUEST_TOO_LARGE~;

	usz body_in_hbuf = n - (hdr_end + 4);
	char[] body = {};
	if (ph.content_length > 0)
	{
		body = alloc::new_array(allocator, char, (sz)ph.content_length);
		defer catch alloc::free(allocator, body.ptr);
		usz copied = body_in_hbuf < ph.content_length ? body_in_hbuf : ph.content_length;
		if (copied > 0) mem::copy(body.ptr, &hbuf[hdr_end + 4], (sz)copied);
		usz offset = copied;
		while (offset < ph.content_length)
		{
			long remain = timeout_ms - started.to_now().to_ms();
			if (remain <= 0) return TIMEOUT~;
			sz got = transport_read_wait(t, body[offset..ph.content_length - 1], remain)!;
			if (got <= 0) return READ_ERROR~;
			offset += (usz)got;
		}
	}

	return (HttpRequest){
		.method = ph.method,
		.path = ph.path,
		.query = ph.query,
		.content_type = ph.content_type,
		.authorization = ph.authorization,
		.body = body,
		._buf = hbuf,
	};
}

// Send `data`, looping over partial writes. Errors are ignored on dead peers.
fn void write_all(net::Socket* sock, char[] data)
{
	usz off = 0;
	while (off < data.len)
	{
		if (try w = sock.write(data[off..data.len - 1]))
		{
			if (w == 0) return;
			off += (usz)w;
		}
		else
		{
			return;
		}
	}
}

<* Map an HTTP status code to its standard reason phrase. *>
fn String status_text(int status)
{
	switch (status)
	{
		case 200: return "OK";
		case 202: return "Accepted";
		case 204: return "No Content";
		case 400: return "Bad Request";
		case 401: return "Unauthorized";
		case 403: return "Forbidden";
		case 404: return "Not Found";
		case 405: return "Method Not Allowed";
		case 409: return "Conflict";
		case 413: return "Payload Too Large";
		case 500: return "Internal Server Error";
		case 503: return "Service Unavailable";
		default:  return "OK";
	}
}

fn void write_response(net::Socket* sock, int status, String content_type, char[] body)
{
	char[1024] hdr_buf;
	char[] hdr = io::bprintf(&hdr_buf,
		"HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
		status, status_text(status), content_type, body.len) ?? (char[]){};
	if (hdr.len > 0) write_all(sock, hdr);
	if (body.len > 0) write_all(sock, body);
}

<*
 Write an HTTP/1.1 response over a non-blocking Transport. Errors on closed peers are ignored.

 @param t : "Connected TCP or TLS transport"
 @param status : "HTTP status code"
 @param [in] content_type : "MIME type for Content-Type header"
 @param [in] body : "Response payload bytes"
 @param timeout_ms : "Total write deadline in milliseconds"
*>
fn void write_response_transport(transport::Transport t, int status, String content_type, char[] body, long timeout_ms = 60_000)
{
	char[1024] hdr_buf;
	char[] hdr = io::bprintf(&hdr_buf,
		"HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
		status, status_text(status), content_type, body.len) ?? (char[]){};
	if (hdr.len > 0)
	{
		if (catch transport_write_all(t, hdr, timeout_ms)) return;
	}
	if (body.len > 0) (void)transport_write_all(t, body, timeout_ms);
}

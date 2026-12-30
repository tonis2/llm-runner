<*
 TLS certificate, fingerprint pin, and Bearer token helpers shared by the
 async server and the HTTP client.
*>
module server::tls_util;

import grpc::transport;
import std::io::file;
import std::io::path;
import std::math::random;
import std::os::process;

excuse INVALID_PIN, CERT_GEN_FAILED;

const String HEX_DIGITS @local = "0123456789abcdef";

<*
 Format a 32-byte SHA-256 digest as 64 lowercase hexadecimal characters.

 @param [&inout] allocator : "Allocator owning the returned string"
 @param digest : "Raw SHA-256 digest bytes"

 @return "64-character lowercase hex string"
*>
fn String format_sha256_hex(Allocator allocator, char[32] digest)
{
	char[] out = alloc::new_array(allocator, char, 64);
	foreach (i, b : digest)
	{
		out[i * 2] = HEX_DIGITS[(usz)(b >> 4)];
		out[i * 2 + 1] = HEX_DIGITS[(usz)(b & 0x0f)];
	}
	return (String)out;
}

fn int? hex_nibble(char c) @local
{
	switch
	{
		case c >= '0' && c <= '9': return (int)(c - '0');
		case c >= 'a' && c <= 'f': return (int)(c - 'a' + 10);
		case c >= 'A' && c <= 'F': return (int)(c - 'A' + 10);
		default: return INVALID_PIN~;
	}
}

<*
 Parse a SHA-256 certificate pin (`"sha256:<hex>"` or raw hex; colons ignored).

 @param [in] text : "Fingerprint pin string"

 @return "Decoded 32-byte SHA-256 digest"
 @return? INVALID_PIN
*>
fn char[32]? parse_sha256_pin(String text)
{
	String s = text.trim();
	if (s.len >= 7)
	{
		String prefix = s[:7];
		bool has_prefix = true;
		String want = "sha256:";
		foreach (i, c : prefix)
		{
			char lower = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
			if (lower != want[i]) { has_prefix = false; break; }
		}
		if (has_prefix) s = s[7..].trim();
	}

	char[32] out;
	usz nibbles = 0;
	int high = 0;
	foreach (c : s)
	{
		if (c == ':' || c == ' ' || c == '\t') continue;
		if (nibbles >= 64) return INVALID_PIN~;
		int v = hex_nibble(c)!;
		if ((nibbles & 1) == 0)
		{
			high = v;
		}
		else
		{
			out[nibbles >> 1] = (char)((high << 4) | v);
		}
		nibbles++;
	}
	if (nibbles != 64) return INVALID_PIN~;
	return out;
}

<*
 Compare two byte slices in constant time with respect to their contents.

 @param [in] a : "First slice"
 @param [in] b : "Second slice"

 @return "True when lengths and all bytes match"
*>
fn bool constant_time_eq(char[] a, char[] b)
{
	if (a.len != b.len) return false;
	char diff = 0;
	foreach (i, v : a) diff |= v ^ b[i];
	return diff == 0;
}

<*
 Generate a random 256-bit Bearer token as 64 lowercase hexadecimal characters.

 @param [&inout] allocator : "Allocator owning the returned token"

 @return "64-character random hex token"
*>
fn String generate_random_token(Allocator allocator)
{
	char[32] ent = random::entropy();
	return format_sha256_hex(allocator, ent);
}

fn bool is_ip_literal(String host) @local
{
	if (host.contains(":")) return true;
	bool saw_digit = false;
	foreach (c : host)
	{
		if (c >= '0' && c <= '9') { saw_digit = true; continue; }
		if (c == '.') continue;
		return false;
	}
	return saw_digit;
}

fn String dir_of(String file_path) @local
{
	if (try slash = file_path.rindex_of("/"))
	{
		if (slash > 0) return file_path[:slash];
	}
	return "";
}

<*
 Generate a self-signed ECDSA P-256 certificate and key if either file is missing.

 @param [in] cert_path : "Destination path for the PEM certificate"
 @param [in] key_path : "Destination path for the PEM private key"
 @param [in] extra_sans : "Extra IP addresses or DNS names to include in subjectAltName"

 @return? CERT_GEN_FAILED
*>
fn void? ensure_self_signed_cert(String cert_path, String key_path, String[] extra_sans = {}) => @pool()
{
	if (file::is_file(cert_path) && file::is_file(key_path)) return;

	String cert_dir = dir_of(cert_path);
	if (cert_dir.len > 0 && !file::is_dir(cert_dir))
	{
		(void)path::mkdir(cert_dir, recursive: true);
	}
	String key_dir = dir_of(key_path);
	if (key_dir.len > 0 && !file::is_dir(key_dir))
	{
		(void)path::mkdir(key_dir, recursive: true);
	}

	DString sans;
	sans.tinit(128);
	sans.append("IP:127.0.0.1,DNS:localhost");
	foreach (entry : extra_sans)
	{
		String s = entry.trim();
		if (s.len == 0 || s == "127.0.0.1" || s == "localhost" || s == "0.0.0.0" || s == "::") continue;
		sans.append_char(',');
		if (is_ip_literal(s))
		{
			sans.appendf("IP:%s", s);
		}
		else
		{
			sans.appendf("DNS:%s", s);
		}
	}

	String san_ext = string::tformat("subjectAltName=%s", sans.str_view());
	String[] cmd = {
		"openssl", "req", "-x509",
		"-newkey", "ec",
		"-pkeyopt", "ec_paramgen_curve:prime256v1",
		"-keyout", key_path,
		"-out", cert_path,
		"-days", "3650",
		"-nodes",
		"-subj", "/CN=llm-runner",
		"-addext", san_ext,
	};
	int? code = process::run(cmd, options: INHERIT_ENV | STDERR_TO_STDOUT);
	if (catch code) return CERT_GEN_FAILED~;
	if (code != 0) return CERT_GEN_FAILED~;
	if (!file::is_file(cert_path) || !file::is_file(key_path)) return CERT_GEN_FAILED~;
	(void)file::chmod(key_path, USER_READ | USER_WRITE);
}

<*
 Read a PEM certificate file and return its `"sha256:<64-hex>"` leaf fingerprint.

 @param [&inout] allocator : "Allocator owning the returned string"
 @param [in] cert_path : "Path to the PEM certificate file"

 @return "Formatted SHA-256 fingerprint string"
 @return? CERT_GEN_FAILED
*>
fn String? cert_file_fingerprint(Allocator allocator, String cert_path) => @pool()
{
	char[]? pem = file::load(tmem, cert_path);
	if (catch pem) return CERT_GEN_FAILED~;
	char[32]? digest = transport::cert_pem_sha256((String)pem);
	if (catch digest) return CERT_GEN_FAILED~;
	String hex = format_sha256_hex(tmem, digest);
	return string::format(allocator, "sha256:%s", hex);
}

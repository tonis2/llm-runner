<*
 Video reading for `llm::host`: tries Vulkan Video (`VK_KHR_video_decode_h264`)
 when a capable GPU is present, then pure-C3 `image::mp4` (Baseline/Main/High
 progressive 4:2:0 8-bit H.264), and falls back to `ffprobe` + streaming
 `ffmpeg` for other codecs, containers, or rotated clips.
*>
module llm::host;

import three;
import image;
import image::mp4;
import std::io::file;
import std::math;
import std::os::posix;
import std::os::process;

<* Maximum accepted image or video dimension passed across the host boundary. *>
const uint MAX_IMAGE_DIM = 32768;

excuse VIDEO_NOT_FOUND, VIDEO_FFMPEG_MISSING, VIDEO_PROBE_FAILED, VIDEO_DECODE_FAILED, VIDEO_ENCODE_FAILED;

ulong encode_temp_seq @local;

<* Active backend for an open `VideoSession`. *>
enum VideoKind
{
	NONE,
	VULKAN,
	MP4,
	FFMPEG,
}

<*
 Owns one open video stream for sequential or seeked frame reads.
 `path` and `frame_buf` are allocated on `mem` and released by `close()`.
*>
struct VideoSession
{
	VideoKind kind;
	String path;       // owned on mem
	uint width;
	uint height;
	usz frames;
	float fps;

	three::VideoDecoder vk_dec;
	mp4::Video mp4;

	process::Process proc;
	bool proc_open;
	bool proc_eof;
	sz last_frame;     // last decoded frame index; -1 when none
	char[] frame_buf;  // owned on mem; width * height * 3 bytes for FFMPEG
}

fn float parse_rate(String s) @local
{
	if (try slash = s.index_of("/"))
	{
		double num = s[:slash].to_double() ?? 0.0;
		double den = s[slash + 1..].to_double() ?? 0.0;
		if (den > 0.0 && num > 0.0 && math::is_finite(num / den))
		{
			return (float)(num / den);
		}
		return 0.0f;
	}
	double v = s.to_double() ?? 0.0;
	return (v > 0.0 && math::is_finite(v)) ? (float)v : 0.0f;
}

// Reads stdout to EOF before joining so the child cannot block on a full pipe.
fn String? run_ffprobe(String[] argv) @local
{
	process::Process? spawned = process::spawn(
		argv,
		options: INHERIT_ENV | NO_WINDOW,
		in: process::CAPTURE,
		out: process::CAPTURE,
		err: process::CAPTURE,
	);
	if (catch err = spawned)
	{
		if (err == process::FAILED_TO_START_PROCESS) return VIDEO_FFMPEG_MISSING~;
		return VIDEO_PROBE_FAILED~;
	}
	process::Process proc = spawned;
	defer proc.destroy();

	DString out;
	out.tinit(1024);
	char[4096] chunk;
	while (true)
	{
		sz? n = proc.read_stdout(&chunk[0], chunk.len);
		if (catch n) return VIDEO_PROBE_FAILED~;
		if (n == 0) break;
		out.append_string((String)chunk[:n]);
	}
	CInt? code = proc.join();
	if (catch code) return VIDEO_PROBE_FAILED~;
	if (code != 0) return VIDEO_PROBE_FAILED~;
	return out.str_view();
}

struct ProbeResult @local
{
	uint width;
	uint height;
	usz frames;
	float fps;
}

fn ProbeResult? probe_ffmpeg(String path) @local => @pool()
{
	String[*] probe_cmd = {
		"ffprobe", "-v", "error", "-select_streams", "v:0",
		"-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:format=duration:stream_tags=rotate:stream_side_data=rotation",
		"-of", "default=noprint_wrappers=1", path,
	};
	String text = run_ffprobe(&probe_cmd)!;

	uint width;
	uint height;
	float avg_fps;
	float r_fps;
	usz nb_frames;
	double duration;
	bool swap_dims;

	foreach (raw_line : text.tsplit("\n"))
	{
		String line = raw_line.trim();
		if (line.len == 0) continue;
		sz? eq = line.index_of("=");
		if (catch eq) continue;
		String key = line[:eq].trim();
		String val = line[eq + 1..].trim();
		if (val.len == 0 || val == "N/A") continue;
		switch (key)
		{
			case "width":
				if (try w = val.to_uint()) width = w;
			case "height":
				if (try h = val.to_uint()) height = h;
			case "avg_frame_rate":
				if (avg_fps <= 0.0f) avg_fps = parse_rate(val);
			case "r_frame_rate":
				if (r_fps <= 0.0f) r_fps = parse_rate(val);
			case "nb_frames":
				if (try n = val.to_ulong()) nb_frames = (usz)n;
			case "duration":
				if (duration <= 0.0)
				{
					if (try d = val.to_double())
					{
						if (math::is_finite(d) && d > 0.0) duration = d;
					}
				}
			case "TAG:rotate":
			case "rotation":
				if (try rot_d = val.to_double())
				{
					if (math::is_finite(rot_d))
					{
						int rot = (int)math::round(rot_d);
						if (math::abs(rot) % 180 == 90) swap_dims = true;
					}
				}
			default:
				break;
		}
	}

	if (swap_dims)
	{
		uint tmp = width;
		width = height;
		height = tmp;
	}
	float fps = avg_fps > 0.0f ? avg_fps : r_fps;
	if (fps <= 0.0f) fps = 30.0f;

	usz frames = nb_frames;
	if (frames == 0 && duration > 0.0)
	{
		frames = (usz)math::max(1.0, math::round(duration * (double)fps));
	}
	if (frames == 0)
	{
		String[*] count_cmd = {
			"ffprobe", "-v", "error", "-select_streams", "v:0",
			"-count_packets", "-show_entries", "stream=nb_read_packets",
			"-of", "default=noprint_wrappers=1:nokey=1", path,
		};
		String pkt_text = run_ffprobe(&count_cmd)!;
		foreach (raw_line : pkt_text.tsplit("\n"))
		{
			String line = raw_line.trim();
			if (line.len == 0) continue;
			if (try n = line.to_ulong())
			{
				frames = (usz)n;
				break;
			}
		}
	}

	if (width == 0 || width > MAX_IMAGE_DIM || height == 0 || height > MAX_IMAGE_DIM || frames == 0)
	{
		return VIDEO_PROBE_FAILED~;
	}
	return (ProbeResult){ width, height, frames, fps };
}

<*
 Terminate and reap the active `ffmpeg` child process, if any.

 @param [&inout] self : "Video session owning the process"
*>
fn void VideoSession.stop_ffmpeg(&self)
{
	if (!self.proc_open) return;
	if (!self.proc_eof && self.proc.is_alive)
	{
		(void)self.proc.terminate();
	}
	(void)self.proc.join();
	self.proc.destroy();
	self.proc_open = false;
	self.proc_eof = false;
}

<*
 Close the active video, stop any child process, and free all owned buffers.

 @param [&inout] self : "Video session to close"
*>
fn void VideoSession.close(&self)
{
	self.stop_ffmpeg();
	if (self.kind == VULKAN) self.vk_dec.close();
	if (self.kind == MP4) self.mp4.close();
	if (self.frame_buf.len > 0) mem::free(self.frame_buf);
	if (self.path.len > 0) alloc::free(mem, self.path.ptr);
	*self = { .last_frame = -1 };
}

<*
 Open `path`, reusing the current session when the same path (and GPU for Vulkan)
 is already open.

 @param [&inout] self : "Video session to populate"
 @param [in] path : "Filesystem path to the video file"
 @param gpu : "Optional GPU with `VK_KHR_video_decode_h264` support"

 @return? VIDEO_NOT_FOUND, VIDEO_FFMPEG_MISSING, VIDEO_PROBE_FAILED
*>
fn void? VideoSession.open(&self, String path, three::Gpu* gpu = null)
{
	if (self.kind != NONE && self.path == path && (self.kind != VULKAN || self.vk_dec.gpu == gpu)) return;
	self.close();
	if (!file::exists(path)) return VIDEO_NOT_FOUND~;

	if (gpu != null && gpu.limits.video_decode_h264)
	{
		three::VideoDecoder dec;
		if (try dec.open(gpu, path))
		{
			self.kind = VULKAN;
			self.path = path.copy(mem);
			self.width = dec.width;
			self.height = dec.height;
			self.frames = dec.frames;
			self.fps = dec.fps;
			self.vk_dec = dec;
			self.last_frame = -1;
			return;
		}
	}

	if (try native = mp4::open(path))
	{
		if (native.rotation == 0)
		{
			self.kind = MP4;
			self.path = path.copy(mem);
			self.width = native.width;
			self.height = native.height;
			self.frames = native.frames;
			self.fps = native.fps;
			self.mp4 = native;
			self.last_frame = -1;
			return;
		}
		native.close();
	}

	ProbeResult info = probe_ffmpeg(path)!;
	self.kind = FFMPEG;
	self.path = path.copy(mem);
	self.width = info.width;
	self.height = info.height;
	self.frames = info.frames;
	self.fps = info.fps;
	self.last_frame = -1;
}

fn image::Image VideoSession.copy_frame_buf(&self)
{
	char[] pixels = mem::new_array(char, (sz)self.frame_buf.len);
	pixels[..] = self.frame_buf[..];
	return {
		.width = self.width,
		.height = self.height,
		.bit_depth = 8,
		.format = RGB,
		.pixels = pixels,
		.allocator = mem,
	};
}

fn void? VideoSession.spawn_ffmpeg(&self, usz start_frame) => @pool()
{
	self.stop_ffmpeg();
	// Inherit stderr with `-v error` so diagnostic output cannot block a pipe.
	process::Process? spawned;
	if (start_frame == 0)
	{
		String[*] argv = {
			"ffmpeg", "-nostdin", "-v", "error",
			"-i", self.path, "-map", "0:v:0",
			"-fps_mode", "passthrough",
			"-f", "rawvideo", "-pix_fmt", "rgb24", "-",
		};
		spawned = process::spawn(
			&argv,
			options: INHERIT_ENV | NO_WINDOW,
			in: process::CAPTURE,
			out: process::CAPTURE,
			err: process::INHERIT,
		);
	}
	else
	{
		String filter = string::tformat("select=gte(n\\,%d)", (long)start_frame);
		String[*] argv = {
			"ffmpeg", "-nostdin", "-v", "error",
			"-i", self.path, "-map", "0:v:0",
			"-vf", filter,
			"-fps_mode", "passthrough",
			"-f", "rawvideo", "-pix_fmt", "rgb24", "-",
		};
		spawned = process::spawn(
			&argv,
			options: INHERIT_ENV | NO_WINDOW,
			in: process::CAPTURE,
			out: process::CAPTURE,
			err: process::INHERIT,
		);
	}
	if (catch err = spawned)
	{
		if (err == process::FAILED_TO_START_PROCESS) return VIDEO_FFMPEG_MISSING~;
		return VIDEO_DECODE_FAILED~;
	}
	self.proc = spawned;
	self.proc_open = true;
	self.proc_eof = false;
	self.last_frame = start_frame > 0 ? (sz)start_frame - 1 : -1;
}

<*
 Decode frame `k` (0-based display order) as an owned RGB8 image on `mem`.

 @param [&inout] self : "Open video session"
 @param k : "Zero-based frame index"
 @require self.kind != NONE : "Video session is not open"

 @return "RGB8 image owned by the caller; release with `image.free()`"
 @return? mp4::NO_FRAME, VIDEO_FFMPEG_MISSING, VIDEO_DECODE_FAILED, mp4::Video.frame!, three::VideoDecoder.frame!
*>
fn image::Image? VideoSession.frame(&self, usz k)
{
	if (k >= self.frames) return mp4::NO_FRAME~;
	if (self.kind == VULKAN) return self.vk_dec.frame(k);
	if (self.kind == MP4) return self.mp4.frame(k);

	usz frame_bytes = (usz)self.width * (usz)self.height * 3;
	if (self.frame_buf.len != frame_bytes)
	{
		if (self.frame_buf.len > 0) mem::free(self.frame_buf);
		self.frame_buf = mem::new_array(char, (sz)frame_bytes);
	}

	if (self.last_frame == (sz)k) return self.copy_frame_buf();

	if (!self.proc_open || self.proc_eof || (sz)k < self.last_frame)
	{
		self.spawn_ffmpeg(k)!;
	}

	while (self.last_frame < (sz)k)
	{
		usz got = 0;
		while (got < frame_bytes)
		{
			sz? n = self.proc.read_stdout(&self.frame_buf[got], (sz)(frame_bytes - got));
			if (catch n)
			{
				self.proc_eof = true;
				return VIDEO_DECODE_FAILED~;
			}
			if (n == 0)
			{
				self.proc_eof = true;
				return mp4::NO_FRAME~;
			}
			got += (usz)n;
		}
		self.last_frame++;
	}
	return self.copy_frame_buf();
}

<*
 Encode packed RGB8 frames (and optional interleaved float32 LE audio) into an
 H.264/AAC MP4 byte buffer via `ffmpeg`.

 @param width : "Frame width in pixels (2..MAX_IMAGE_DIM)"
 @param height : "Frame height in pixels (2..MAX_IMAGE_DIM)"
 @param fps : "Output frame rate (> 0)"
 @param [in] rgb_frames : "Packed RGB8 frames, size divisible by width * height * 3"
 @param [in] audio_f32 : "Optional interleaved little-endian float32 PCM samples"
 @param sample_rate : "Audio sample rate in Hz"
 @param audio_channels : "Audio channel count"
 @require width >= 2 && width <= MAX_IMAGE_DIM : "Invalid video width"
 @require height >= 2 && height <= MAX_IMAGE_DIM : "Invalid video height"
 @require fps > 0.0f : "Invalid fps"

 @return "Owned MP4 bytes on `mem`; release with `mem::free`"
 @return? VIDEO_FFMPEG_MISSING, VIDEO_ENCODE_FAILED
*>
fn char[]? encode_video_mp4(
	uint width,
	uint height,
	float fps,
	char[] rgb_frames,
	char[] audio_f32 = {},
	uint sample_rate = 32000,
	uint audio_channels = 2
) => @pool()
{
	usz frame_bytes = (usz)width * (usz)height * 3;
	if (frame_bytes == 0 || rgb_frames.len == 0 || (rgb_frames.len % frame_bytes) != 0)
	{
		return VIDEO_ENCODE_FAILED~;
	}
	bool has_audio = audio_f32.len > 0;
	if (has_audio && (sample_rate == 0 || audio_channels == 0 || (audio_f32.len % ((usz)audio_channels * 4)) != 0))
	{
		return VIDEO_ENCODE_FAILED~;
	}

	ulong seq = ++encode_temp_seq;
	int pid = 0;
	$if env::POSIX:
		pid = (int)posix::getpid();
	$endif
	String tmp_mp4 = string::tformat("/tmp/llm_encode_%d_%d.mp4", pid, seq);
	String tmp_audio = string::tformat("/tmp/llm_audio_%d_%d.raw", pid, seq);
	defer (void)file::delete(tmp_mp4);
	defer if (has_audio) (void)file::delete(tmp_audio);

	if (has_audio)
	{
		if (catch file::save(tmp_audio, audio_f32)) return VIDEO_ENCODE_FAILED~;
	}

	String size_arg = string::tformat("%dx%d", width, height);
	String fps_arg = string::tformat("%.6f", (double)fps);
	String sr_arg = string::tformat("%d", sample_rate);
	String ch_arg = string::tformat("%d", audio_channels);

	process::Process? spawned;
	if (has_audio)
	{
		String[*] argv = {
			"ffmpeg", "-y", "-nostdin", "-v", "error",
			"-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size_arg, "-r", fps_arg, "-i", "-",
			"-f", "f32le", "-ar", sr_arg, "-ac", ch_arg, "-i", tmp_audio,
			"-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
			"-c:a", "aac", "-b:a", "192k",
			"-movflags", "+faststart", tmp_mp4,
		};
		spawned = process::spawn(
			&argv,
			options: INHERIT_ENV | NO_WINDOW,
			in: process::CAPTURE,
			out: process::CAPTURE,
			err: process::INHERIT,
		);
	}
	else
	{
		String[*] argv = {
			"ffmpeg", "-y", "-nostdin", "-v", "error",
			"-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size_arg, "-r", fps_arg, "-i", "-",
			"-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
			"-movflags", "+faststart", tmp_mp4,
		};
		spawned = process::spawn(
			&argv,
			options: INHERIT_ENV | NO_WINDOW,
			in: process::CAPTURE,
			out: process::CAPTURE,
			err: process::INHERIT,
		);
	}
	if (catch err = spawned)
	{
		if (err == process::FAILED_TO_START_PROCESS) return VIDEO_FFMPEG_MISSING~;
		return VIDEO_ENCODE_FAILED~;
	}
	process::Process proc = spawned;
	defer proc.destroy();

	usz off = 0;
	while (off < rgb_frames.len)
	{
		usz chunk = rgb_frames.len - off;
		if (chunk > 4 * 1024 * 1024) chunk = 4 * 1024 * 1024;
		sz? wrote = proc.write_stdin(rgb_frames[off:chunk]);
		if (catch wrote)
		{
			(void)proc.terminate();
			(void)proc.join();
			return VIDEO_ENCODE_FAILED~;
		}
		if (wrote <= 0)
		{
			(void)proc.terminate();
			(void)proc.join();
			return VIDEO_ENCODE_FAILED~;
		}
		off += (usz)wrote;
	}
	CInt? code = proc.join();
	if (catch code) return VIDEO_ENCODE_FAILED~;
	if (code != 0) return VIDEO_ENCODE_FAILED~;

	char[]? mp4_bytes = file::load(mem, tmp_mp4);
	if (catch mp4_bytes) return VIDEO_ENCODE_FAILED~;
	return mp4_bytes;
}

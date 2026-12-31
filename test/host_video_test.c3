<*
 Tests for `llm::host::VideoSession`: native MP4 path, `ffprobe`/`ffmpeg`
 fallback for High-profile / B-frame / rotated clips, seeking, and missing files.

     c3c test --test-noleak --test-filter host_video
*>
module llm::host::video_test;

import llm::host;
import image;
import std::core::test;
import std::io::file;
import std::io::path;
import std::os::process;

const String TEST_DIR = "build/test_host_video";
const String BASELINE_MP4 = "lib/three.c3l/lib/image.c3l/test/baseline_96x64.mp4";
const String HIGH_MP4 = "lib/three.c3l/lib/image.c3l/test/high_64x48.mp4";

fn void check_frame(VideoSession* v, usz k, uint want_w, uint want_h)
{
	image::Image img = v.frame(k)!!;
	defer img.free();
	test::@check(img.width == want_w && img.height == want_h, "frame %d size %dx%d (want %dx%d)", k, img.width, img.height, want_w, want_h);
	test::@check(img.format == RGB && img.pixels.len == (usz)want_w * want_h * 3, "frame %d format/len", k);
}

fn void run_ffmpeg_gen(String[] cmd)
{
	CInt code = process::run(
		cmd,
		options: INHERIT_ENV | NO_WINDOW,
		in: process::CAPTURE,
		out: process::CAPTURE,
		err: process::INHERIT,
	)!!;
	test::@check(code == 0, "ffmpeg failed with exit code %d", code);
}

fn void baseline_uses_native_mp4() @test
{
	VideoSession v = { .last_frame = -1 };
	defer v.close();
	v.open(BASELINE_MP4)!!;
	test::@check(v.kind == MP4, "expected native MP4 backend");
	test::@check(v.width == 96 && v.height == 64 && v.frames == 12, "baseline metadata %dx%d x%d", v.width, v.height, v.frames);
	check_frame(&v, 0, 96, 64);
	check_frame(&v, 1, 96, 64);
	check_frame(&v, 0, 96, 64);
}

fn void high_profile_falls_back_to_ffmpeg() @test
{
	VideoSession v = { .last_frame = -1 };
	defer v.close();
	v.open(HIGH_MP4)!!;
	test::@check(v.kind == FFMPEG, "expected FFMPEG fallback backend");
	test::@check(v.width == 64 && v.height == 48 && v.frames == 3, "high metadata %dx%d x%d", v.width, v.height, v.frames);
	test::@check(v.fps > 23.9f && v.fps < 24.1f, "high fps %f", v.fps);

	// Sequential reads, cached repeat read, backward seek, and direct forward jump.
	image::Image f0 = v.frame(0)!!;
	defer f0.free();
	check_frame(&v, 1, 64, 48);
	image::Image f2 = v.frame(2)!!;
	defer f2.free();
	image::Image f2_cached = v.frame(2)!!;
	defer f2_cached.free();
	test::@check(f2.pixels == f2_cached.pixels, "cached frame 2 differs");

	image::Image f0_seek = v.frame(0)!!;
	defer f0_seek.free();
	test::@check(f0.pixels == f0_seek.pixels, "seek back to frame 0 differs");

	image::Image f2_jump = v.frame(2)!!;
	defer f2_jump.free();
	test::@check(f2.pixels == f2_jump.pixels, "direct jump to frame 2 differs");
}

fn void bframes_and_rotation_decode_with_ffmpeg() @test
{
	(void)path::rmtree((Path)TEST_DIR);
	(void)path::mkdir(TEST_DIR, true);
	defer (void)path::rmtree((Path)TEST_DIR);

	String bframe_path = TEST_DIR +++ "/bframes.mp4";
	String rotated_path = TEST_DIR +++ "/rotated.mp4";

	String[*] gen_bframes = {
		"ffmpeg", "-y", "-nostdin", "-v", "error",
		"-f", "lavfi", "-i", "testsrc2=size=80x60:rate=30:duration=0.5",
		"-c:v", "libx264", "-profile:v", "high", "-bf", "3",
		"-pix_fmt", "yuv420p", bframe_path,
	};
	run_ffmpeg_gen(&gen_bframes);

	VideoSession v = { .last_frame = -1 };
	defer v.close();
	v.open(bframe_path)!!;
	test::@check(v.kind == FFMPEG, "expected FFMPEG for B-frame High profile clip");
	test::@check(v.width == 80 && v.height == 60 && v.frames == 15, "bframe metadata %dx%d x%d", v.width, v.height, v.frames);
	image::Image bf0 = v.frame(0)!!;
	defer bf0.free();
	image::Image bf7 = v.frame(7)!!;
	defer bf7.free();
	image::Image bf14 = v.frame(14)!!;
	defer bf14.free();
	image::Image bf7_again = v.frame(7)!!;
	defer bf7_again.free();
	test::@check(bf7.pixels == bf7_again.pixels, "bframe seek to frame 7 differs");
	test::@check(bf0.pixels != bf14.pixels, "testsrc2 frames 0 and 14 unexpectedly identical");

	String[*] gen_rotated = {
		"ffmpeg", "-y", "-nostdin", "-v", "error",
		"-display_rotation", "90",
		"-f", "lavfi", "-i", "testsrc2=size=80x60:rate=30:duration=0.2",
		"-c:v", "libx264", "-profile:v", "high", "-bf", "2",
		"-pix_fmt", "yuv420p", rotated_path,
	};
	run_ffmpeg_gen(&gen_rotated);

	v.open(rotated_path)!!;
	test::@check(v.kind == FFMPEG, "expected FFMPEG for rotated clip");
	test::@check(v.width == 60 && v.height == 80, "expected swapped dims 60x80, got %dx%d", v.width, v.height);
	check_frame(&v, 0, 60, 80);
	check_frame(&v, 2, 60, 80);
}

fn void missing_video_returns_not_found() @test
{
	VideoSession v = { .last_frame = -1 };
	defer v.close();
	test::@error(v.open("build/test_host_video/does_not_exist.mp4"), host::VIDEO_NOT_FOUND);
}

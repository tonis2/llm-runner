<*
 Tests for `llm::host::VideoSession`: Vulkan Video (`VK_KHR_video_decode_h264`),
 native pure-C3 `image::mp4` (Baseline/Main/High + B-frames), and `ffprobe`/`ffmpeg`
 fallback for VP9/WebM and rotated clips.

     c3c test --test-noleak --test-filter host_video
*>
module llm::host::video_test;

import llm::host;
import three;
import vk;
import image;
import std::core::test;
import std::io;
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

fn void high_profile_and_bframes_use_native_mp4() @test
{
	VideoSession v = { .last_frame = -1 };
	defer v.close();
	v.open(HIGH_MP4)!!;
	test::@check(v.kind == MP4, "expected native MP4 backend for High profile");
	test::@check(v.width == 64 && v.height == 48 && v.frames == 3, "high metadata %dx%d x%d", v.width, v.height, v.frames);
	test::@check(v.fps > 23.9f && v.fps < 24.1f, "high fps %f", v.fps);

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

	(void)path::rmtree((Path)TEST_DIR);
	(void)path::mkdir(TEST_DIR, true);
	defer (void)path::rmtree((Path)TEST_DIR);

	String bframe_path = TEST_DIR +++ "/bframes.mp4";
	String[*] gen_bframes = {
		"ffmpeg", "-y", "-nostdin", "-v", "error",
		"-f", "lavfi", "-i", "testsrc2=size=128x96:rate=24",
		"-frames:v", "15",
		"-c:v", "libx264", "-profile:v", "high", "-bf", "3",
		"-pix_fmt", "yuv420p", bframe_path,
	};
	run_ffmpeg_gen(&gen_bframes);

	v.open(bframe_path)!!;
	test::@check(v.kind == MP4, "expected native MP4 for B-frame High profile clip");
	test::@check(v.width == 128 && v.height == 96 && v.frames == 15, "bframe metadata %dx%d x%d", v.width, v.height, v.frames);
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
}

fn void vulkan_video_decodes_high_profile() @test
{
	vk::Instance instance = three::create_instance(validate: true, headless: true)!!;
	defer vk::destroyInstance(instance, null);
	three::Gpu gpu;
	gpu.init(instance, (vk::SurfaceKHR)null, validate: true)!!;
	defer gpu.free();
	if (!gpu.limits.video_decode_h264)
	{
		io::printn("skipping vulkan_video_decodes_high_profile (no VK_KHR_video_decode_h264 queue)");
		return;
	}
	gpu.begin_capture();
	defer gpu.end_capture();

	(void)path::rmtree((Path)TEST_DIR);
	(void)path::mkdir(TEST_DIR, true);
	defer (void)path::rmtree((Path)TEST_DIR);

	String clip_path = TEST_DIR +++ "/vk_high.mp4";
	String[*] gen = {
		"ffmpeg", "-y", "-nostdin", "-v", "error",
		"-f", "lavfi", "-i", "testsrc2=size=128x96:rate=24",
		"-frames:v", "16",
		"-c:v", "libx264", "-profile:v", "high", "-bf", "3",
		"-x264-params", "b-pyramid=normal:8x8dct=1",
		"-pix_fmt", "yuv420p", clip_path,
	};
	run_ffmpeg_gen(&gen);

	VideoSession vk_v = { .last_frame = -1 };
	defer vk_v.close();
	vk_v.open(clip_path, &gpu)!!;
	test::@check(vk_v.kind == VULKAN, "expected VULKAN backend");

	VideoSession cpu_v = { .last_frame = -1 };
	defer cpu_v.close();
	cpu_v.open(clip_path)!!;
	test::@check(cpu_v.kind == MP4, "expected MP4 backend for reference");

	for (usz k = 0; k < 16; k++)
	{
		image::Image got = vk_v.frame(k)!!;
		defer got.free();
		image::Image want = cpu_v.frame(k)!!;
		defer want.free();
		test::@check(got.pixels == want.pixels, "vulkan frame %d differs from CPU MP4", k);
	}
	image::Image s2 = vk_v.frame(2)!!;
	defer s2.free();
	image::Image w2 = cpu_v.frame(2)!!;
	defer w2.free();
	test::@check(s2.pixels == w2.pixels, "vulkan seek frame 2 differs from CPU MP4");

	test::@check(gpu.sink.errors.len() == 0, "Vulkan validation errors: %s", gpu.sink.errors.str_view());
}

fn void vp9_and_rotated_fall_back_to_ffmpeg() @test
{
	(void)path::rmtree((Path)TEST_DIR);
	(void)path::mkdir(TEST_DIR, true);
	defer (void)path::rmtree((Path)TEST_DIR);

	String webm_path = TEST_DIR +++ "/vp9.webm";
	String[*] gen_vp9 = {
		"ffmpeg", "-y", "-nostdin", "-v", "error",
		"-f", "lavfi", "-i", "testsrc2=size=80x60:rate=24",
		"-frames:v", "6",
		"-c:v", "libvpx-vp9", "-b:v", "200k",
		"-pix_fmt", "yuv420p", webm_path,
	};
	run_ffmpeg_gen(&gen_vp9);

	VideoSession v = { .last_frame = -1 };
	defer v.close();
	v.open(webm_path)!!;
	test::@check(v.kind == FFMPEG, "expected FFMPEG for VP9/WebM");
	test::@check(v.width == 80 && v.height == 60, "vp9 metadata %dx%d", v.width, v.height);
	check_frame(&v, 0, 80, 60);
	check_frame(&v, 3, 80, 60);

	String raw_mp4 = TEST_DIR +++ "/raw.mp4";
	String rotated_path = TEST_DIR +++ "/rotated.mp4";
	String[*] gen_raw = {
		"ffmpeg", "-y", "-nostdin", "-v", "error",
		"-f", "lavfi", "-i", "testsrc2=size=80x60:rate=30",
		"-frames:v", "6",
		"-c:v", "libx264", "-profile:v", "high", "-bf", "2",
		"-pix_fmt", "yuv420p", raw_mp4,
	};
	run_ffmpeg_gen(&gen_raw);
	String[*] gen_rot = {
		"ffmpeg", "-y", "-nostdin", "-v", "error",
		"-display_rotation:v:0", "90",
		"-i", raw_mp4, "-c", "copy", rotated_path,
	};
	run_ffmpeg_gen(&gen_rot);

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

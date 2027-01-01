<*
 Unit tests for C3 host extensions needed by MiniMax H3:
 5D safetensors shapes, `encode_video_mp4` with stereo float32 audio,
 and `VideoSession` decode round-trip.

     c3c test --test-noleak --test-filter minimax_host
*>
module llm::host::minimax_host_test @test;

import llm;
import llm::host;
import std::core::mem;
import std::core::test;
import std::io::file;
import std::io::path;
import std::math;

const String TEST_DIR = "build/test_minimax_host";

fn void test_safetensors_5d_shape()
{
	(void)path::rmtree((path::Path)TEST_DIR);
	(void)path::mkdir(TEST_DIR, true);
	defer (void)path::rmtree((path::Path)TEST_DIR);

	String st_path = TEST_DIR +++ "/five_d.safetensors";
	String header = `{"w5":{"dtype":"F32","shape":[2,1,2,3,4],"data_offsets":[0,192]}}`;
	usz total = 8 + header.len + 192;
	char[] buf = mem::new_array(char, (sz)total);
	defer mem::free(buf);
	ulong hlen = (ulong)header.len;
	char[8] hbytes = bitcast(hlen, char[8]);
	buf[0:8] = hbytes[..];
	buf[8:header.len] = ((char[])header)[..];
	file::save(st_path, buf)!!;

	llm::SafetensorsFile st = llm::safetensors_open(st_path)!!;
	defer st.close();
	llm::SafetensorsTensorInfo* info = st.find_tensor("w5")!!;
	test::eq(info.n_dims, 5u);
	test::eq(info.shape[0], 2ul);
	test::eq(info.shape[1], 1ul);
	test::eq(info.shape[2], 2ul);
	test::eq(info.shape[3], 3ul);
	test::eq(info.shape[4], 4ul);
}

fn void test_encode_video_mp4_with_audio()
{
	(void)path::rmtree((path::Path)TEST_DIR);
	(void)path::mkdir(TEST_DIR, true);
	defer (void)path::rmtree((path::Path)TEST_DIR);

	uint w = 64;
	uint h = 64;
	uint n_frames = 5;
	float fps = 24.0f;
	char[] rgb = mem::new_array(char, (sz)((usz)n_frames * w * h * 3));
	defer mem::free(rgb);
	for (uint f = 0; f < n_frames; f++)
	{
		for (uint y = 0; y < h; y++)
		{
			for (uint x = 0; x < w; x++)
			{
				usz off = ((usz)f * w * h + (usz)y * w + x) * 3;
				rgb[off + 0] = (char)(x * 4);
				rgb[off + 1] = (char)(y * 4);
				rgb[off + 2] = (char)(f * 50);
			}
		}
	}

	uint sr = 32000;
	uint ch = 2;
	usz n_samples = (usz)(sr * n_frames / 24);
	float[] pcm = mem::new_array(float, (sz)(n_samples * ch));
	defer mem::free(pcm);
	for (usz i = 0; i < n_samples; i++)
	{
		float s = (float)(0.25 * math::sin(2.0 * math::PI * 440.0 * (double)i / (double)sr));
		pcm[i * 2 + 0] = s;
		pcm[i * 2 + 1] = -s;
	}
	char[] pcm_bytes = ((char*)pcm.ptr)[:pcm.len * 4];

	char[] mp4 = host::encode_video_mp4(w, h, fps, rgb, pcm_bytes, sr, ch)!!;
	defer mem::free(mp4);
	test::@check(mp4.len > 1000, "encoded mp4 unexpectedly small: %d bytes", (long)mp4.len);

	String out_path = TEST_DIR +++ "/av.mp4";
	file::save(out_path, mp4)!!;

	host::VideoSession v = { .last_frame = -1 };
	defer v.close();
	v.open(out_path)!!;
	test::eq(v.width, w);
	test::eq(v.height, h);
	test::eq(v.frames, (usz)n_frames);
}

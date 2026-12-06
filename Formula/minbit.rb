class Minbit < Formula
  desc "Cross-platform minimum-bit lossless compressor (Bitwise Context Mixing)"
  homepage "https://github.com/NeiH4207/minbit"
  url "https://github.com/NeiH4207/minbit/archive/refs/tags/v3.5.0.tar.gz"
  sha256 "800abc7c5be77d09b29a15224b22e6103efb807b09fc56775f0586f382745767"
  license "MIT"
  head "https://github.com/NeiH4207/minbit.git", branch: "main"

  depends_on "cmake" => :build

  def install
    args = %w[
      -DMINBIT_NATIVE_OPT=OFF
      -DMINBIT_BUILD_TESTS=OFF
    ]
    system "cmake", "-S", ".", "-B", "build", *args, *std_cmake_args
    system "cmake", "--build", "build"
    system "cmake", "--install", "build"
  end

  test do
    assert_match "minbit", shell_output("#{bin}/minbit --version")

    sample = testpath/"sample.txt"
    sample.write("MinBit Homebrew verification payload! " * 250)

    system bin/"minbit", "c", "-0", "-T2", "-q", sample, testpath/"sample.mbit"
    system bin/"minbit", "t", "-q", testpath/"sample.mbit"
    system bin/"minbit", "d", "-q", testpath/"sample.mbit", testpath/"restored.txt"
    assert_equal sample.read, (testpath/"restored.txt").read

    (testpath/"proj/sub").mkpath
    (testpath/"proj/sub/a.txt").write("Homebrew dir tar.mbit test!\n" * 50)
    system bin/"minbit", "-0", "-q", testpath/"proj"
    assert_predicate testpath/"proj.tar.mbit", :exist?
    system bin/"minbit", "-q", testpath/"proj.tar.mbit", "-C", testpath/"unpacked"
    assert_equal (testpath/"proj/sub/a.txt").read, (testpath/"unpacked/proj/sub/a.txt").read

    (testpath/"capi_test.c").write <<~EOS
      #include <assert.h>
      #include <string.h>
      #include "minbit.h"
      int main(void) {
        const char *msg = "Hello Homebrew libminbit!";
        uint8_t *comp = NULL, *dec = NULL;
        size_t csz = 0, dsz = 0;
        assert(minbit_compress_alloc(msg, strlen(msg), &comp, &csz, NULL) == MINBIT_OK);
        assert(minbit_decompress_alloc(comp, csz, &dec, &dsz, NULL) == MINBIT_OK);
        assert(dsz == strlen(msg) && memcmp(dec, msg, dsz) == 0);
        minbit_free(comp);
        minbit_free(dec);
        return 0;
      }
    EOS
    system ENV.cc, "-std=c11", testpath/"capi_test.c",
           "-I#{include}", "-L#{lib}", "-lminbit", "-o", testpath/"capi_test"
    system testpath/"capi_test"

    assert_predicate lib/"pkgconfig/minbit.pc", :exist?
    assert_match "-lminbit", (lib/"pkgconfig/minbit.pc").read
    assert_predicate lib/"cmake/minbit/minbitConfig.cmake", :exist?
  end
end

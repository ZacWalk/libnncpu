// system.cpp - what mlp asks of the operating system: random bytes for seed 0 and checkpoint names, and files
// written whole before they replace another. The only file with an operating system's headers.

#include "mlp_model.h"

#include <cerrno>
#include <cstdio>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <io.h>
#else
#include <fcntl.h>
#include <sys/random.h>
#include <unistd.h>
#endif

namespace
{
	std::FILE* open_new(const std::filesystem::path& path)
	{
#if defined(_WIN32)
		std::FILE* file = nullptr;
		return _wfopen_s(&file, path.c_str(), L"wbx") == 0 ? file : nullptr;
#else
		return std::fopen(path.c_str(), "wbx");
#endif
	}

	bool flush_to_disk(std::FILE* file)
	{
		if (std::fflush(file) != 0) return false;
#if defined(_WIN32)
		return _commit(_fileno(file)) == 0;
#else
		return ::fsync(fileno(file)) == 0;
#endif
	}

#if !defined(_WIN32) && !defined(__APPLE__)
	bool read_urandom(unsigned char* buffer, std::size_t size)
	{
		const int descriptor = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
		if (descriptor < 0) return false;
		while (size > 0)
		{
			const ssize_t got = ::read(descriptor, buffer, size);
			if (got < 0 && errno == EINTR) continue;
			if (got <= 0)
			{
				::close(descriptor);
				return false;
			}
			buffer += got;
			size -= static_cast<std::size_t>(got);
		}
		return ::close(descriptor) == 0;
	}
#endif
}

namespace mlp_detail
{
	bool system_random(void* buffer, const std::size_t size)
	{
#if defined(_WIN32)
		if (size > 0xFFFFFFFFu) return false;
		return BCryptGenRandom(nullptr, static_cast<PUCHAR>(buffer), static_cast<ULONG>(size),
		                       BCRYPT_USE_SYSTEM_PREFERRED_RNG) >= 0;
#elif defined(__APPLE__)
		auto* bytes = static_cast<unsigned char*>(buffer);
		for (std::size_t done = 0; done < size;)
		{
			const std::size_t chunk = size - done < 256 ? size - done : 256; // getentropy's most
			if (getentropy(bytes + done, chunk) != 0) return false;
			done += chunk;
		}
		return true;
#else
		auto* bytes = static_cast<unsigned char*>(buffer);
		std::size_t done = 0;
		while (done < size)
		{
			const ssize_t got = ::getrandom(bytes + done, size - done, 0);
			if (got < 0 && errno == EINTR) continue;
			// A kernel older than getrandom (3.17) still has the device.
			if (got < 0) return errno == ENOSYS && read_urandom(bytes + done, size - done);
			done += static_cast<std::size_t>(got);
		}
		return true;
#endif
	}

	bool system_write_new(const std::filesystem::path& path, const unsigned char* data, const std::size_t size)
	{
		std::FILE* file = open_new(path);
		if (file == nullptr) return false;
		const bool written = std::fwrite(data, 1, size, file) == size && flush_to_disk(file);
		const bool closed = std::fclose(file) == 0;
		if (written && closed) return true;
		std::error_code ignored;
		std::filesystem::remove(path, ignored);
		return false;
	}

	bool system_replace(const std::filesystem::path& from, const std::filesystem::path& to)
	{
#if defined(_WIN32)
		return MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
		return std::rename(from.c_str(), to.c_str()) == 0;
#endif
	}
}

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

// A 3D vector can represent a position, a direction, or an RGB color.
struct Vec3 {
    double x, y, z;

    Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    double dot(Vec3 b) const { return x * b.x + y * b.y + z * b.z; }
    Vec3 unit() const { return *this * (1.0 / std::sqrt(dot(*this))); }
};

using Color = Vec3;

// A ray starts at origin. at(t) gives the point t units along a unit direction.
struct Ray {
    Vec3 origin, direction;
    Vec3 at(double t) const { return origin + direction * t; }
};

struct Material {
    Color color;
    double reflectivity;
};

struct Sphere {
    Vec3 center;
    double radius;
    Material material;
};

// Store the nearest hit so far, its surface normal, and its material.
struct Hit {
    double distance;
    Vec3 normal;
    Material material;
};

constexpr double epsilon = 1e-5;
constexpr Vec3 light{-3, 5, 0};
constexpr std::array<Sphere, 3> spheres{{
    {{-1.15, 0.8, -4.5}, 0.8, {{0.85, 0.18, 0.12}, 0.50}},
    {{0.75, 1.0, -5.3}, 1.0, {{0.12, 0.35, 0.85}, 0.65}},
    {{0.25, 0.45, -3.2}, 0.45, {{0.85, 0.63, 0.15}, 0.35}},
}};

// Find the nearest surface before limit. For shadow rays, limit is the distance to the light.
bool closest_hit(const Ray& ray, double limit, Hit& hit) {
    hit.distance = limit;

    // Ground plane at y = 0.
    if (ray.direction.y < -epsilon) {
        const double t = -ray.origin.y / ray.direction.y;
        if (t > epsilon && t < hit.distance) {
            hit = {t, {0, 1, 0}, {{0.45, 0.49, 0.52}, 0.10}};
        }
    }

    // Solve the ray-sphere quadratic for a unit-length ray direction.
    for (const Sphere& sphere : spheres) {
        const Vec3 offset = ray.origin - sphere.center;
        const double half_b = offset.dot(ray.direction);
        const double c = offset.dot(offset) - sphere.radius * sphere.radius;
        const double discriminant = half_b * half_b - c;
        if (discriminant < 0) continue;

        const double root = std::sqrt(discriminant);
        double t = -half_b - root;
        if (t <= epsilon) t = -half_b + root;
        if (t > epsilon && t < hit.distance) {
            hit = {t, (ray.at(t) - sphere.center).unit(), sphere.material};
        }
    }
    return hit.distance < limit;
}

// Compute one ray sample: find a surface, shade it, then follow any reflection.
Color trace_ray(const Ray& ray, int bounces_left) {
    Hit hit{};
    if (!closest_hit(ray, std::numeric_limits<double>::infinity(), hit)) {
        const double blend = std::clamp(0.5 * (ray.direction.y + 1), 0.0, 1.0);
        return Color{0.87, 0.92, 1} * (1 - blend) + Color{0.25, 0.48, 0.8} * blend;
    }

    // The surface offset helps the next ray avoid hitting the same surface immediately.
    const Vec3 origin = ray.at(hit.distance) + hit.normal * epsilon;
    const Vec3 to_light = light - origin;
    const double light_distance = std::sqrt(to_light.dot(to_light));
    const Vec3 light_direction = to_light * (1.0 / light_distance);
    Hit blocker{};
    double diffuse = std::max(0.0, hit.normal.dot(light_direction));
    // A blocker between the surface and the light removes the direct light contribution.
    if (diffuse > 0 && closest_hit({origin, light_direction}, light_distance, blocker)) {
        diffuse = 0;
    }
    const Color local_color = hit.material.color * (0.18 + 0.82 * diffuse);

    // At zero remaining bounces, keep the local lighting and stop tracing reflections.
    if (bounces_left == 0 || hit.material.reflectivity == 0) return local_color;

    // Reflect the incoming direction around the surface normal.
    const Vec3 reflected = ray.direction - hit.normal * (2 * ray.direction.dot(hit.normal));
    const double weight = hit.material.reflectivity;
    return local_color * (1 - weight)
        + trace_ray({origin, reflected.unit()}, bounces_left - 1) * weight;
}

// Trace four rays through fixed positions inside one pixel and average their colors.
Color render_pixel(int x, int y, int width, int height) {
    constexpr std::array<double, 2> offsets{0.25, 0.75};
    constexpr Vec3 camera{0, 1.35, 0};
    const double aspect = static_cast<double>(width) / height;
    Color sum{};
    for (double dy : offsets) {
        for (double dx : offsets) {
            // Convert the sample position into camera coordinates. Image rows grow downward.
            const double u = (2 * (x + dx) / width - 1) * aspect;
            const double v = 1 - 2 * (y + dy) / height;
            const Vec3 direction{0.46 * u, 0.46 * v - 0.13, -1};
            sum = sum + trace_ray({camera, direction.unit()}, 3);
        }
    }
    return sum * 0.25;
}

// Apply a simple gamma correction and convert one channel to an 8-bit value.
unsigned char to_byte(double linear) {
    const double corrected = std::sqrt(std::clamp(linear, 0.0, 1.0));
    return static_cast<unsigned char>(std::lround(255 * corrected));
}

// Scheduling starts here. All modes use the same scene and pixel calculation.
using Pixel = std::array<unsigned char, 3>;
using Image = std::vector<Pixel>;
using Clock = std::chrono::steady_clock;

struct RenderResult {
    double total_ms;
    std::vector<double> worker_ms;
};

enum class Schedule { cyclic_pixels, cyclic_tiles, dynamic_tiles };

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void write_pixel(Image& image, int x, int y, int width, int height) {
    const Color color = render_pixel(x, y, width, height);
    // Skip y full rows, then move x columns into the current row.
    image[y * width + x] = {to_byte(color.x), to_byte(color.y), to_byte(color.z)};
}

double render_serial(Image& image, int width, int height) {
    const auto start = Clock::now();
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            write_pixel(image, x, y, width, height);
        }
    }
    return elapsed_ms(start);
}

void render_tile(Image& image, int width, int height,
                 int tile, int tiles_across, int tile_size) {
    const int x_begin = (tile % tiles_across) * tile_size;
    const int y_begin = (tile / tiles_across) * tile_size;

    // Clip the last row and column of tiles to the image boundaries.
    const int x_end = std::min(x_begin + tile_size, width);
    const int y_end = std::min(y_begin + tile_size, height);
    for (int y = y_begin; y < y_end; ++y) {
        for (int x = x_begin; x < x_end; ++x) {
            write_pixel(image, x, y, width, height);
        }
    }
}

RenderResult render_parallel(Image& image, int width, int height,
                             Schedule schedule, int thread_count, int tile_size = 1) {
    const int tiles_across = (width + tile_size - 1) / tile_size;
    const int tiles_down = (height + tile_size - 1) / tile_size;
    const int tile_count = tiles_across * tiles_down;

    std::atomic<int> next_tile{0};
    RenderResult result{0, std::vector<double>(thread_count)};
    std::vector<std::thread> workers;
    workers.reserve(thread_count);

    // Time thread launch, rendering, and join. The image is already allocated.
    const auto start = Clock::now();
    try {
        for (int id = 0; id < thread_count; ++id) {
            // Copy id so each worker retains its own starting index.
            workers.emplace_back([&, id] {
                const auto worker_start = Clock::now();

                switch (schedule) {
                    case Schedule::cyclic_pixels:
                        // With three workers, worker 0 renders pixels 0, 3, 6, ...
                        for (int i = id; i < width * height; i += thread_count) {
                            write_pixel(image, i % width, i / width, width, height);
                        }
                        break;

                    case Schedule::cyclic_tiles:
                        // Use the same round-robin pattern for whole tiles.
                        for (int tile = id; tile < tile_count; tile += thread_count) {
                            render_tile(image, width, height, tile, tiles_across, tile_size);
                        }
                        break;

                    case Schedule::dynamic_tiles:
                        while (true) {
                            // fetch_add returns a unique old value to each caller.
                            // The counter only assigns IDs, so relaxed ordering is enough.
                            const int tile = next_tile.fetch_add(1, std::memory_order_relaxed);
                            if (tile >= tile_count) break;
                            render_tile(image, width, height, tile, tiles_across, tile_size);
                        }
                        break;
                }

                // Every worker writes to a separate position in both shared vectors.
                result.worker_ms[id] = elapsed_ms(worker_start);
            });
        }
    } catch (const std::system_error&) {
        // If a launch fails, wait for the workers already started before returning.
        for (std::thread& worker : workers) worker.join();
        throw;
    }

    for (std::thread& worker : workers) worker.join();
    result.total_ms = elapsed_ms(start);
    return result;
}

bool save_ppm(const char* filename, const Image& image, int width, int height) {
    std::ofstream output(filename, std::ios::binary);
    // The binary PPM header is followed by three RGB bytes per pixel.
    output << "P6\n" << width << ' ' << height << "\n255\n";
    for (const Pixel& pixel : image) {
        output.write(reinterpret_cast<const char*>(pixel.data()), pixel.size());
    }
    output.close();
    if (!output) {
        std::cerr << "Could not write " << filename << '\n';
        return false;
    }
    std::cout << "Wrote " << filename << " (" << width << " x " << height << ")\n";
    return true;
}

bool benchmark(const Image& baseline, int width, int height, double serial_ms) {
    Image image(baseline.size());
    constexpr std::array<int, 3> thread_counts{2, 3, 4};
    constexpr std::array<int, 2> tile_sizes{16, 32};
    double best_ms = std::numeric_limits<double>::infinity();
    std::string best_configuration;

    auto run = [&](Schedule schedule, const char* name, int threads, int tile_size = 1) {
        // Clear the buffer outside the timer so a skipped pixel cannot inherit old RGB values.
        std::fill(image.begin(), image.end(), Pixel{0, 0, 0});
        const RenderResult result = render_parallel(
            image, width, height, schedule, threads, tile_size);

        // Equality compares all RGB bytes after the threads have joined.
        const bool matches = image == baseline;
        const double speedup = serial_ms / result.total_ms;
        const double efficiency = 100.0 * speedup / threads;
        std::string configuration = std::string(name) + ", threads=" + std::to_string(threads);
        if (schedule != Schedule::cyclic_pixels) {
            configuration += ", tile=" + std::to_string(tile_size);
        }
        std::cout << configuration << " | " << result.total_ms << " ms"
                  << " | speedup=" << speedup << "x"
                  << " | efficiency=" << efficiency << "%"
                  << " | RGB match=" << (matches ? "yes" : "NO") << '\n';
        for (int id = 0; id < threads; ++id) {
            std::cout << "  Thread " << id << ": " << result.worker_ms[id] << " ms\n";
        }

        if (matches && result.total_ms < best_ms) {
            best_ms = result.total_ms;
            best_configuration = configuration;
        }
        return matches;
    };

    for (int threads : thread_counts) {
        if (!run(Schedule::cyclic_pixels, "Static cyclic pixels", threads)) return false;
        for (int size : tile_sizes) {
            if (!run(Schedule::cyclic_tiles, "Static cyclic tiles", threads, size)) return false;
            if (!run(Schedule::dynamic_tiles, "Dynamic tiles", threads, size)) return false;
        }
    }
    std::cout << "Fastest parallel run: " << best_configuration
              << " (" << best_ms << " ms)\n";
    return true;
}

int main(int argc, char* argv[]) {
    bool preview = false;
    bool run_benchmark = false;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--preview") {
            preview = true;
        } else if (option == "--benchmark") {
            run_benchmark = true;
        } else {
            std::cerr << "Usage: " << argv[0] << " [--preview] [--benchmark]\n";
            return 1;
        }
    }

    const int width = preview ? 320 : 3840;
    const int height = preview ? 200 : 2400;
    Image baseline(width * height);

    // The serial image supplies both the reference RGB values and T1.
    const double serial_ms = render_serial(baseline, width, height);
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Single-threaded (" << width << " x " << height
              << "): " << serial_ms << " ms\n";

    // File writing and image comparisons are outside the timed render regions.
    if (!save_ppm(preview ? "preview.ppm" : "render.ppm", baseline, width, height)) return 1;
    if (run_benchmark) {
        try {
            if (!benchmark(baseline, width, height, serial_ms)) return 1;
        } catch (const std::system_error& error) {
            std::cerr << "Could not start all render threads: " << error.what() << '\n';
            return 1;
        }
    }
}

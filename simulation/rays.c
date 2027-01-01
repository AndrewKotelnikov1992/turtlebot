// First-return ray marching, same spacing and azimuths as apartment.py.
#include <math.h>
#include <stdint.h>

void scan(const uint8_t *free_grid, uint8_t *seen, int width, int height,
          double cell, double x, double y, double a, double *out, int count) {
    for (int i = 0; i < count; ++i) {
        double theta = a + M_PI * (2.0 * i / (count - 1) - 1);
        double dx = cos(theta), dy = sin(theta);
        out[i] = INFINITY;
        for (int j = 0; ; ++j) {
            double t = .03 + j * (.45 * cell);
            if (t >= 10.) break;
            int u = floor((x + dx*t) / cell), v = floor((y + dy*t) / cell);
            if (u < 0 || v < 0 || u >= width || v >= height || !free_grid[v*width+u]) {
                out[i] = t;
                break;
            }
            seen[v*width+u] = 1;
        }
    }
}

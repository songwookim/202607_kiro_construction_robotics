#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
double dot(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

struct Edge {
    double normal[3], tangent[3], origin[3];
    double offset, foot_rate, length, length_rate, axial_low, axial_high, scale;
};

struct RayEdge {
    double denominator, numerator, numerator_shift, foot, foot_rate, foot_shift, sigma;
};

std::vector<Edge> load_edges(const double* rows, std::size_t count) {
    std::vector<Edge> geometry;
    geometry.reserve(count);
    for (std::size_t k = 0; k < count; ++k) {
        const double* e = rows + 16 * k;
        geometry.push_back({{e[0], e[1], e[2]}, {e[3], e[4], e[5]}, {e[6], e[7], e[8]},
                            e[9], e[10], e[11], e[12], e[13], e[14], e[15]});
    }
    return geometry;
}
}

extern "C" void hbeam_lateral_costs(
    std::size_t ray_count, const double* apices, const double* directions,
    const double* returns, const double* origin, const double* axis, const double* across,
    std::size_t edge_count, const double* edges, std::size_t shift_count,
    const double* shifts, double* scores) {
    const double infinity = std::numeric_limits<double>::infinity();
    const double normalizer = std::sqrt(2.0 * std::acos(-1.0));
    const double station_shift = dot(across, axis);
    const auto geometry = load_edges(edges, edge_count);
    std::vector<RayEdge> projections(edge_count);
    for (std::size_t i = 0; i < ray_count; ++i) {
        const double* a = apices + 3 * i;
        const double* d = directions + 3 * i;
        const double limit = returns[4 * i];
        const double measured = returns[4 * i + 1];
        const double weight = returns[4 * i + 2];
        const std::size_t half = returns[4 * i + 3] != 0.;
        const double offset[] = {a[0] - origin[0], a[1] - origin[1], a[2] - origin[2]};
        const double station = dot(offset, axis);
        const double station_rate = dot(d, axis);

        for (std::size_t k = 0; k < edge_count; ++k) {
            const auto& edge = geometry[k];
            const double incidence = dot(d, edge.normal);
            const double from_edge[] = {a[0] - edge.origin[0], a[1] - edge.origin[1], a[2] - edge.origin[2]};
            projections[k] = {incidence, edge.offset - dot(a, edge.normal), dot(across, edge.normal),
                              dot(from_edge, edge.tangent), dot(d, edge.tangent), dot(across, edge.tangent),
                              edge.scale / std::clamp(std::abs(incidence), 1.e-9, 1.)};
        }
        for (std::size_t j = 0; j < shift_count; ++j) {
            const double shift = shifts[j];
            double best = infinity;
            double sigma = projections.back().sigma;
            for (std::size_t k = 0; k < edge_count; ++k) {
                const auto& ray = projections[k];
                if (ray.denominator >= 0.) continue;
                const double range = (ray.numerator + shift * ray.numerator_shift) / ray.denominator;
                if (!(range > 0. && range < best)) continue;
                const auto& edge = geometry[k];
                const double along = station - shift * station_shift + range * station_rate;
                if (along < edge.axial_low || along > edge.axial_high) continue;
                const double foot = ray.foot - shift * ray.foot_shift + range * ray.foot_rate - along * edge.foot_rate;
                if (!(foot >= 0. && foot <= edge.length + along * edge.length_rate)) continue;
                best = range;
                sigma = ray.sigma;
            }
            double face = 0.;
            double other = 1. / std::max(limit, sigma);
            if (std::isfinite(best)) {
                const double residual = measured - best;
                const double z = residual / sigma;
                face = std::exp(-.5 * z * z) / (sigma * normalizer);
                other = 1. / std::max(residual < 0. ? best : limit - best, sigma);
            }
            scores[2 * j + half] -= weight * std::log(face + other);
        }
    }
}

extern "C" void hbeam_associate_section(
    std::size_t count, const double* points, std::size_t edge_count, const double* edges,
    const double* origin, const double* axis, double axial_margin,
    std::int64_t* owners, double* residuals, double* distances, std::uint8_t* interiors) {
    const auto geometry = load_edges(edges, edge_count);
    const double infinity = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < count; ++i) {
        const double* point = points + 3 * i;
        const double from_origin[] = {point[0] - origin[0], point[1] - origin[1], point[2] - origin[2]};
        const double station = dot(from_origin, axis);
        double best = infinity;
        owners[i] = -1;
        residuals[i] = 0.;
        interiors[i] = 0;
        for (std::size_t k = 0; k < geometry.size(); ++k) {
            const auto& edge = geometry[k];
            if (station < edge.axial_low - axial_margin || station > edge.axial_high + axial_margin) continue;
            const double from_edge[] = {point[0] - edge.origin[0], point[1] - edge.origin[1], point[2] - edge.origin[2]};
            const double foot = dot(from_edge, edge.tangent) - station * edge.foot_rate;
            const double length = edge.length + station * edge.length_rate;
            const double residual = dot(point, edge.normal) - edge.offset;
            const double outside = foot - std::min(std::max(foot, 0.), length);
            const double distance = residual * residual + outside * outside;
            if (distance < best) {
                best = distance;
                owners[i] = static_cast<std::int64_t>(k);
                residuals[i] = residual;
                interiors[i] = foot >= 0. && foot <= length;
            }
        }
        distances[i] = std::sqrt(best);
    }
}

extern "C" void hbeam_segment_box_hits(
    std::size_t count, const double* origins, const double* endpoints,
    const std::int64_t* indices, const double* box, std::uint8_t* hit) {
    const double infinity = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < count; ++i) {
        const double* origin = origins + 3 * indices[i];
        const double* endpoint = endpoints + 3 * indices[i];
        double lo = -infinity, hi = infinity;
        bool outside = false;
        for (std::size_t k = 0; k < 3; ++k) {
            const double direction = endpoint[k] - origin[k];
            if (std::abs(direction) < 1.e-14) {
                outside |= origin[k] < box[k] || origin[k] > box[k + 3];
            } else {
                const double a = (box[k] - origin[k]) / direction;
                const double b = (box[k + 3] - origin[k]) / direction;
                lo = std::max(lo, std::min(a, b));
                hi = std::min(hi, std::max(a, b));
            }
        }
        hit[i] = !outside && hi >= std::max(lo, 0.) && lo < 1.;
    }
}

extern "C" void hbeam_blocked_intervals(
    std::size_t segment_count, const double* starts, const double* ends,
    std::size_t plane_count, const double* normals, const double* offsets,
    const double* along, double reach, double* lower, double* upper) {
    const double infinity = std::numeric_limits<double>::infinity();
    const double tol = 1.e-12;
    std::vector<double> a(plane_count + 2), b(plane_count + 2), c(plane_count + 2);
    for (std::size_t k = 0; k < plane_count; ++k) b[k] = -along[k];
    a[plane_count] = -1.;
    a[plane_count + 1] = 1.;
    for (std::size_t i = 0; i < segment_count; ++i) {
        const double* start = starts + 3 * i;
        const double* end = ends + 3 * i;
        const double direction[] = {end[0] - start[0], end[1] - start[1], end[2] - start[2]};
        const double length = std::sqrt(dot(direction, direction));
        const double epsilon = std::min(.25, 1.e-8 / std::max(length, 1.e-15));
        c[plane_count] = -epsilon;
        c[plane_count + 1] = 1. - epsilon;
        for (std::size_t k = 0; k < plane_count; ++k) {
            a[k] = dot(direction, normals + 3 * k);
            c[k] = offsets[k] - dot(start, normals + 3 * k);
        }
        double lo = -reach, hi = reach;
        auto constrain = [&](double coefficient, double bound) {
            if (coefficient > tol) hi = std::min(hi, bound / coefficient);
            else if (coefficient < -tol) lo = std::max(lo, bound / coefficient);
            else if (bound < -1.e-10) hi = -infinity;
        };
        for (std::size_t k = 0; k < a.size(); ++k) {
            if (std::abs(a[k]) <= tol) constrain(b[k], c[k]);
        }
        // Eliminate the open segment's fraction by pairing its lower and upper bounds.
        for (std::size_t left = 0; left < a.size() && hi >= lo; ++left) {
            if (a[left] >= -tol) continue;
            for (std::size_t right = 0; right < a.size() && hi >= lo; ++right) {
                if (a[right] <= tol) continue;
                const double coefficient = b[right] * a[left] - b[left] * a[right];
                const double bound = c[right] * a[left] - c[left] * a[right];
                constrain(-coefficient, -bound);
            }
        }
        lower[i] = lo;
        upper[i] = hi;
    }
}

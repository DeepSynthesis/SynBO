/* Gryffin pure-categorical KDE, with contiguous observations at each BNN draw.
 * Compile with -O3 -ffp-contract=off to retain the native arithmetic order.
 * Input blocks and observations are not padded. */
#include <stddef.h>

void categorical_density(
    const double *a, const double *b, const double *c, const double *d,
    size_t draws, size_t observations, const double *objectives,
    double lower_bound, double inverse_volume, double *restrict probabilities,
    double *restrict output)
{
    double first[observations];
    for (size_t i = 0; i < observations; ++i) probabilities[i] = 0.;
    for (size_t s = 0; s < draws; ++s) {
        size_t offset = s * observations;
        if (d) {
            for (size_t i = 0; i < observations; ++i) {
                size_t k = offset + i;
                probabilities[i] += ((a[k] * b[k]) * c[k]) * d[k];
            }
        } else {
            for (size_t i = 0; i < observations; ++i) {
                size_t k = offset + i;
                probabilities[i] += (a[k] * b[k]) * c[k];
            }
        }
        if (s == 100)
            for (size_t i = 0; i < observations; ++i) first[i] = .01 * probabilities[i];
    }
    double numerator = 0., denominator = 0.;
    for (size_t i = 0; i < observations; ++i) {
        double p = (draws > 101 && first[i] < lower_bound) ? first[i] : probabilities[i] / (double)draws;
        probabilities[i] = p;
        numerator += objectives[i] * p;
        denominator += p;
    }
    output[0] = numerator;
    output[1] = 1. / (inverse_volume + denominator);
}

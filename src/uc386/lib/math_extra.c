/* The 387 routines take doubles. Convert each float argument before
   the call and round the result to float on return. */
#include <math.h>

double fmin(double a, double b) {
    if (isnan(a)) return b;
    if (isnan(b)) return a;
    if (a == b && a == 0.0) return signbit(a) ? a : b;
    return a < b ? a : b;
}

double fmax(double a, double b) {
    if (isnan(a)) return b;
    if (isnan(b)) return a;
    if (a == b && a == 0.0) return signbit(a) ? b : a;
    return a > b ? a : b;
}

double cbrt(double x) {
    if (x == 0.0 || !isfinite(x)) return x;
    double a = fabs(x);
    double r = pow(a, 1.0 / 3.0);
    /* One Newton step corrects the error in the initial exponent. */
    r = (2.0 * r + a / (r * r)) / 3.0;
    return x < 0.0 ? -r : r;
}

float sinf(float x) { return (float)sin(x); }
float cosf(float x) { return (float)cos(x); }
float tanf(float x) { return (float)tan(x); }
float asinf(float x) { return (float)asin(x); }
float acosf(float x) { return (float)acos(x); }
float atanf(float x) { return (float)atan(x); }
float atan2f(float y, float x) { return (float)atan2(y, x); }
float sinhf(float x) { return (float)sinh(x); }
float coshf(float x) { return (float)cosh(x); }
float tanhf(float x) { return (float)tanh(x); }
float asinhf(float x) { return (float)asinh(x); }
float acoshf(float x) { return (float)acosh(x); }
float atanhf(float x) { return (float)atanh(x); }
float sqrtf(float x) { return (float)sqrt(x); }
float cbrtf(float x) { return (float)cbrt(x); }
float powf(float x, float y) { return (float)pow(x, y); }
float fabsf(float x) { return (float)fabs(x); }
float floorf(float x) { return (float)floor(x); }
float ceilf(float x) { return (float)ceil(x); }
float truncf(float x) { return (float)trunc(x); }
float expf(float x) { return (float)exp(x); }
float expm1f(float x) { return (float)expm1(x); }
float logf(float x) { return (float)log(x); }
float log2f(float x) { return (float)log2(x); }
float log10f(float x) { return (float)log10(x); }
float fminf(float a, float b) { return (float)fmin(a, b); }
float fmaxf(float a, float b) { return (float)fmax(a, b); }
float fmodf(float a, float b) { return (float)fmod(a, b); }
float ldexpf(float x, int n) { return (float)ldexp(x, n); }

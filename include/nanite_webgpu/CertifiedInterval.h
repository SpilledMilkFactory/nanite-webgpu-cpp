#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace nanite_webgpu::cpu::interval {
struct R { double lo,hi; explicit R(double x):lo(x),hi(x){} R(double a,double b):lo(a),hi(b){} };
inline double down(double x){return std::nextafter(x,-INFINITY);}
inline double up(double x){return std::nextafter(x,INFINITY);}
inline R operator+(R a,R b){return {down(a.lo+b.lo),up(a.hi+b.hi)};}
inline R operator-(R a,R b){return {down(a.lo-b.hi),up(a.hi-b.lo)};}
inline R operator*(R a,R b){double p[]={a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi};return {down(*std::min_element(p,p+4)),up(*std::max_element(p,p+4))};}
inline R operator/(R a,R b){if(b.lo<=0 && b.hi>=0)throw std::runtime_error("uncertain plane denominator");return a*R{down(1/b.hi),up(1/b.lo)};}
}

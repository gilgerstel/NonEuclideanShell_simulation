#ifndef SHELL_COARSE_TO_FINE_H
#define SHELL_COARSE_TO_FINE_H

#include <gsl/gsl_multimin.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_errno.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

// Experimental coarse-to-fine initialization for fully free shells.
// All energy/gradient evaluations use the original discrete objective.
// Only the allowed displacement subspace changes between stages.
namespace shell_coarse_to_fine {
using Array = std::vector<double>;
using Basis = std::vector<Array>;
using Vec = std::unique_ptr<gsl_vector, decltype(&gsl_vector_free)>;
using Opt = std::unique_ptr<gsl_multimin_fdfminimizer,
                            decltype(&gsl_multimin_fdfminimizer_free)>;

inline Vec vectorOf(size_t n) { return Vec(gsl_vector_calloc(n), &gsl_vector_free); }

inline double dot(const Array& a, const Array& b) {
    double s = 0.0;
    for (size_t i=0; i<a.size(); ++i) s += a[i]*b[i];
    return s;
}

// The legacy shell constructor reads numberNodes, then index,u,v,flag,
// using file ROW ORDER, not the index label, for its internal node order.
inline bool readUV(const std::string& path, size_t dofs, Array& u, Array& v) {
    std::ifstream in(path);
    size_t n=0;
    if (!(in >> n) || n < 3 || dofs != 3*n) return false;
    u.resize(n); v.resize(n);
    for (size_t i=0; i<n; ++i) {
        int index=0, flag=0;
        if (!(in >> index >> u[i] >> v[i] >> flag) || flag != -2 ||
            !std::isfinite(u[i]) || !std::isfinite(v[i])) return false;
    }
    return true;
}

inline bool normalize(Array& a) {
    double lo=a[0], hi=a[0];
    for (double x:a) { lo=std::fmin(lo,x); hi=std::fmax(hi,x); }
    if (!(hi>lo)) return false;
    for (double& x:a) x=2.0*(x-lo)/(hi-lo)-1.0;
    return true;
}

// Build orthonormal scalar polynomial modes in normalized material coordinates.
// Remove the constant (uniform translation) mode; retain linear and higher
// modes, including in-plane displacement. Two-pass Gram-Schmidt for stability.
inline Basis makeBasis(const Array& u, const Array& v, int degree) {
    const size_t n=u.size();
    Basis b;
    b.push_back(Array(n,1.0/std::sqrt(double(n))));
    for (int d=1; d<=degree; ++d) {
        for (int p=0; p<=d; ++p) {
            Array a(n);
            for (size_t i=0;i<n;++i) a[i]=std::pow(u[i],p)*std::pow(v[i],d-p);
            const double original=std::sqrt(dot(a,a));
            for (int pass=0;pass<2;++pass)
                for (const auto& q:b) {
                    double z=dot(q,a);
                    for (size_t i=0;i<n;++i) a[i]-=z*q[i];
                }
            double length=std::sqrt(dot(a,a));
            if (!(length>1.e-10*original)) continue;
            for (double& z:a) z/=length;
            b.push_back(a);
        }
    }
    b.erase(b.begin());
    return b;
}

struct Reduced {
    gsl_multimin_function_fdf* full;
    const gsl_vector* base;
    const Basis* modes;
    gsl_vector* x;
    gsl_vector* g;
};

// x = base + Q z; each scalar mode is allowed in X,Y,Z independently.
inline void lift(const gsl_vector* z, Reduced& r) {
    gsl_vector_memcpy(r.x,r.base);
    for (size_t j=0;j<r.modes->size();++j)
        for (size_t i=0;i<(*r.modes)[j].size();++i)
            for (size_t k=0;k<3;++k) {
                const size_t a=3*i+k;
                gsl_vector_set(r.x,a,gsl_vector_get(r.x,a)+
                    (*r.modes)[j][i]*gsl_vector_get(z,3*j+k));
            }
}

// Chain rule: reduced gradient = Q^T full gradient.
inline void restrictGradient(Reduced& r, gsl_vector* gz) {
    for (size_t j=0;j<r.modes->size();++j)
        for (size_t k=0;k<3;++k) {
            double s=0.0;
            for (size_t i=0;i<(*r.modes)[j].size();++i)
                s+=(*r.modes)[j][i]*gsl_vector_get(r.g,3*i+k);
            gsl_vector_set(gz,3*j+k,s);
        }
}

inline double energy(const gsl_vector* z, void* params) {
    auto& r=*static_cast<Reduced*>(params);
    lift(z,r);
    return r.full->f(r.x,r.full->params);
}
inline void gradient(const gsl_vector* z, void* params, gsl_vector* gz) {
    auto& r=*static_cast<Reduced*>(params);
    lift(z,r);
    r.full->df(r.x,r.full->params,r.g);
    restrictGradient(r,gz);
}
inline void both(const gsl_vector* z, void* params, double* e, gsl_vector* gz) {
    auto& r=*static_cast<Reduced*>(params);
    lift(z,r);
    r.full->fdf(r.x,r.full->params,e,r.g);
    restrictGradient(r,gz);
}

// Separate file for actual initial configuration and coarse-stage results.
// Columns: stage,node,X,Y,Z,energy. Stage 0 = true initial geometry.
inline void snapshot(std::ostream& out, int stage, const gsl_vector* x, double e) {
    if (!out) return;
    for (size_t i=0;i<x->size/3;++i)
        out << stage << ' ' << i << ' ' << gsl_vector_get(x,3*i) << ' '
            << gsl_vector_get(x,3*i+1) << ' ' << gsl_vector_get(x,3*i+2)
            << ' ' << e << '\n';
}

inline void run(gsl_multimin_function_fdf* full, gsl_vector* state,
                const std::string& verticesFileName) {
    Array u,v;
    if (!readUV(verticesFileName,state->size,u,v) || !normalize(u) || !normalize(v)) {
        std::cout << "Coarse-to-fine skipped: expected an unconstrained 2D material mesh.\n";
        return;
    }
    auto base=vectorOf(state->size), x=vectorOf(state->size), g=vectorOf(state->size);
    auto best=vectorOf(state->size);
    double bestE=full->f(state,full->params);
    if (!std::isfinite(bestE)) {
        std::cout << "Coarse-to-fine skipped: initial energy is non-finite.\n";
        return;
    }
    std::ofstream out(verticesFileName+".coarse");
    out << std::setprecision(17);
    snapshot(out,0,state,bestE);
    std::cout << "\n========== COARSE-TO-FINE INITIALIZATION ==========\n"
              << "Initial energy = " << bestE << '\n';
    const int degrees[]={3,5};
    const int maxIterations[]={400,500};
    for (int stage=0;stage<2;++stage) {
        Basis modes=makeBasis(u,v,degrees[stage]);
        const size_t m=3*modes.size();
        if (m==0) continue;
        gsl_vector_memcpy(base.get(),state);
        gsl_vector_memcpy(best.get(),state);
        Reduced r{full,base.get(),&modes,x.get(),g.get()};
        gsl_multimin_function_fdf fun;
        fun.n=m; fun.f=&energy; fun.df=&gradient; fun.fdf=&both; fun.params=&r;
        auto zero=vectorOf(m);
        Opt opt(gsl_multimin_fdfminimizer_alloc(gsl_multimin_fdfminimizer_vector_bfgs2,m),
                &gsl_multimin_fdfminimizer_free);
        if (!opt) { std::cout << "Reduced optimizer allocation failed.\n"; break; }
        int status=gsl_multimin_fdfminimizer_set(opt.get(),&fun,zero.get(),0.01,0.1);
        if (status) {
            std::cout << "Reduced setup failed: " << gsl_strerror(status) << '\n';
            full->f(state,full->params);
            break;
        }
        const double startGrad=gsl_blas_dnrm2(opt->gradient);
        const double tolerance=std::fmax(1.e-5*startGrad,1.e-12);
        const double startE=bestE;
        std::cout << "Stage " << stage+1 << ": degree " << degrees[stage]
                  << ", reduced DOFs = " << m << ", E = " << startE
                  << ", |reduced grad| = " << startGrad << '\n';
        int iter=0;
        for (;iter<maxIterations[stage];++iter) {
            if (gsl_blas_dnrm2(opt->gradient)<=tolerance) break;
            status=gsl_multimin_fdfminimizer_iterate(opt.get());
            // Always inspect the accepted optimizer state, even on ENOPROG.
            lift(opt->x,r);
            const double e=full->f(r.x,full->params);
            if (std::isfinite(e) && e<bestE) {
                bestE=e;
                gsl_vector_memcpy(best.get(),r.x);
            }
            if ((iter+1)%50==0)
                std::cout << "  iter " << iter+1 << ": best E = " << bestE
                          << ", |reduced grad| = " << gsl_blas_dnrm2(opt->gradient) << '\n';
            if (status) { ++iter; break; }
        }
        gsl_vector_memcpy(state,best.get());
        bestE=full->f(state,full->params);
        full->df(state,full->params,g.get());
        restrictGradient(r,zero.get());
        std::cout << "  Stage result: E = " << bestE
                  << ", |reduced grad| = " << gsl_blas_dnrm2(zero.get())
                  << ", |full grad| = " << gsl_blas_dnrm2(g.get())
                  << ", iterations = " << iter << ", status = " << status << '\n';
        snapshot(out,stage+1,state,bestE);
    }
    // Ensure lattice is left at the accepted configuration for full BFGS.
    full->f(state,full->params);
    std::cout << "Handing off to full nodal optimization: E = " << bestE << '\n'
              << "========== END COARSE-TO-FINE INITIALIZATION ==========\n\n";
}
} // namespace shell_coarse_to_fine
#endif

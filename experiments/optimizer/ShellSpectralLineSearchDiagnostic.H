#ifndef SHELL_SPECTRAL_LINE_SEARCH_DIAGNOSTIC_H
#define SHELL_SPECTRAL_LINE_SEARCH_DIAGNOSTIC_H

#include <gsl/gsl_multimin.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_eigen.h>
#include <gsl/gsl_errno.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

// Experimental fixed spectral preconditioner. The objective and the physical
// gradient stopping tolerance are unchanged. All nodal DOFs are retained.
namespace shell_spectral_preconditioner {
using Vec = std::unique_ptr<gsl_vector, decltype(&gsl_vector_free)>;
using Mat = std::unique_ptr<gsl_matrix, decltype(&gsl_matrix_free)>;
using Eig = std::unique_ptr<gsl_eigen_symmv_workspace, decltype(&gsl_eigen_symmv_free)>;
using Opt = std::unique_ptr<gsl_multimin_fdfminimizer, decltype(&gsl_multimin_fdfminimizer_free)>;
inline Vec vec(size_t n) { return Vec(gsl_vector_calloc(n), &gsl_vector_free); }
inline Mat mat(size_t n) { return Mat(gsl_matrix_alloc(n,n), &gsl_matrix_free); }
struct ErrorHandlerGuard {
    gsl_error_handler_t* old;
    ErrorHandlerGuard(): old(gsl_set_error_handler_off()) {}
    ~ErrorHandlerGuard() { gsl_set_error_handler(old); }
};
inline bool finite(const gsl_vector* v) {
    for (size_t i=0;i<v->size;++i)
        if (!std::isfinite(gsl_vector_get(v,i))) return false;
    return true;
}
struct Coordinates {
    gsl_multimin_function_fdf* full;
    const gsl_vector* base;
    const gsl_matrix* P;
    gsl_vector* x;
    gsl_vector* g;
};
inline void lift(const gsl_vector* z, Coordinates& r) {
    gsl_vector_memcpy(r.x,r.base);
    gsl_blas_dgemv(CblasNoTrans,1.0,r.P,z,1.0,r.x);
}
inline double f(const gsl_vector* z, void* ptr) {
    auto& r=*static_cast<Coordinates*>(ptr);
    lift(z,r);
    return r.full->f(r.x,r.full->params);
}
inline void df(const gsl_vector* z, void* ptr, gsl_vector* gz) {
    auto& r=*static_cast<Coordinates*>(ptr);
    lift(z,r);
    r.full->df(r.x,r.full->params,r.g);
    gsl_blas_dgemv(CblasTrans,1.0,r.P,r.g,0.0,gz);
}
inline void fdf(const gsl_vector* z, void* ptr, double* e, gsl_vector* gz) {
    auto& r=*static_cast<Coordinates*>(ptr);
    lift(z,r);
    r.full->fdf(r.x,r.full->params,e,r.g);
    gsl_blas_dgemv(CblasTrans,1.0,r.P,r.g,0.0,gz);
}
// P = V diag(scale), V orthogonal; ||gx|| = ||diag(1/scale) gz||.
inline double physicalNorm(const gsl_vector* gz, const gsl_vector* scale) {
    double n=0.0;
    for (size_t i=0;i<gz->size;++i)
        n=std::hypot(n,gsl_vector_get(gz,i)/gsl_vector_get(scale,i));
    return n;
}

// Read-only audit of the retained physical configuration. Evaluate the
// ORIGINAL energy along two descent directions, independently of GSL's
// line search. Restore the physical configuration before returning.
inline void auditDescent(gsl_multimin_function_fdf* full,
                         const gsl_vector* state, const gsl_matrix* P) {
    const size_t n=state->size;
    auto g=vec(n), combined=vec(n), work=vec(n), direction=vec(n), temp=vec(n);
    if (!g || !combined || !work || !direction || !temp) return;
    const double e0=full->f(state,full->params);
    full->df(state,full->params,g.get());
    const double gn=gsl_blas_dnrm2(g.get());
    double combinedE=0.0;
    full->fdf(state,full->params,&combinedE,combined.get());
    gsl_vector_sub(combined.get(),g.get());
    const double difference=gsl_blas_dnrm2(combined.get());
    const double repeatedE=full->f(state,full->params);
    std::cout << "\n========== DIRECT DESCENT AUDIT ==========\n"
              << "Base E = " << e0 << " |physical grad| = " << gn
              << "\nCombined fdf minus standalone f = " << combinedE-e0
              << "\nRepeated f minus original f = " << repeatedE-e0
              << "\nCombined versus standalone gradient difference = " << difference
              << "\nRelative gradient difference = " << difference/std::fmax(gn,1.e-300) << '\n';
    if (!std::isfinite(e0) || !std::isfinite(gn) || gn==0.0 || !finite(g.get())) {
        full->f(state,full->params);
        std::cout << "Audit skipped: invalid or zero gradient.\n";
        return;
    }
    const double steps[]={1.e-3,3.e-4,1.e-4,3.e-5,1.e-5,3.e-6,1.e-6,
                          3.e-7,1.e-7,3.e-8,1.e-8,3.e-9,1.e-9};
    for (int mode=0;mode<2;++mode) {
        if (mode==0) {
            gsl_vector_memcpy(direction.get(),g.get());
            gsl_vector_scale(direction.get(),-1.0);
        } else {
            gsl_blas_dgemv(CblasTrans,1.0,P,g.get(),0.0,temp.get());
            gsl_blas_dgemv(CblasNoTrans,-1.0,P,temp.get(),0.0,direction.get());
        }
        const double dn=gsl_blas_dnrm2(direction.get());
        if (!(dn>0.0) || !std::isfinite(dn)) continue;
        gsl_vector_scale(direction.get(),1.0/dn);
        double slope=0.0;
        gsl_blas_ddot(g.get(),direction.get(),&slope);
        std::cout << "\nDirection: " << (mode==0?"negative physical gradient":"negative preconditioned gradient")
                  << "\nPredicted directional derivative = " << slope
                  << "\nstep, Eplus-E0, Eminus-E0, centered slope, relative slope error, Armijo\n";
        double bestE=e0,bestStep=0.0;
        for (double h:steps) {
            gsl_vector_memcpy(work.get(),state);
            gsl_blas_daxpy(h,direction.get(),work.get());
            double ep=full->f(work.get(),full->params);
            gsl_vector_memcpy(work.get(),state);
            gsl_blas_daxpy(-h,direction.get(),work.get());
            double em=full->f(work.get(),full->params);
            double measured=(ep-em)/(2.0*h);
            double rel=std::fabs(measured-slope)/std::fmax(std::fabs(slope),1.e-300);
            bool armijo=std::isfinite(ep) && ep<e0 && slope<0.0 && ep<=e0+1.e-4*h*slope;
            if (std::isfinite(ep) && ep<bestE) { bestE=ep; bestStep=h; }
            std::cout << h << ", " << ep-e0 << ", " << em-e0 << ", " << measured
                      << ", " << rel << ", " << (armijo?"YES":"NO") << '\n';
        }
        std::cout << "Best tested positive step = " << bestStep
                  << " | energy change = " << bestE-e0 << '\n';
    }
    const double restored=full->f(state,full->params);
    std::cout << "Restored E = " << restored
              << "\n========== END DIRECT DESCENT AUDIT ==========\n\n";
}

// Returns true if the experimental solver ran, even if it exhausted its
// iteration budget. False means setup failed; state is unchanged and the
// caller may run ordinary BFGS. On true, state contains the best accepted point.
inline bool runPass(gsl_multimin_function_fdf* full, gsl_vector* state,
                    double tolerance, int maxIterations,
                    const std::string& verticesFileName, int& performedIterations) {
    performedIterations=0;
    if (!full || !state || full->n!=state->size || maxIterations<=0 ||
        !std::isfinite(tolerance) || tolerance<=0.0) return false;
    const size_t n=state->size;
    // Dense experimental method: deliberately avoid huge allocations.
    if (n==0 || n>1500) {
        std::cout << "Spectral preconditioning skipped: dense DOF limit 1500.\n";
        return false;
    }
    ErrorHandlerGuard guard;
    auto base=vec(n), work=vec(n), gp=vec(n), gm=vec(n), g=vec(n);
    auto best=vec(n), x=vec(n), z=vec(n), restart=vec(n), scale=vec(n), eval=vec(n);
    auto H=mat(n), P=mat(n);
    Eig ws(gsl_eigen_symmv_alloc(n),&gsl_eigen_symmv_free);
    if (!base || !work || !gp || !gm || !g || !best || !x || !z || !restart ||
        !scale || !eval || !H || !P || !ws) return false;
    gsl_vector_memcpy(base.get(),state);
    gsl_vector_memcpy(best.get(),state);
    gsl_vector_memcpy(work.get(),state);
    auto fail=[&](const char* why) {
        full->f(state,full->params);
        std::cout << "Spectral preconditioning skipped: " << why << '\n';
        return false;
    };
    double bestE=full->f(state,full->params);
    full->df(state,full->params,g.get());
    if (!std::isfinite(bestE) || !finite(g.get())) return fail("non-finite initial data");
    const double initialNorm=gsl_blas_dnrm2(g.get());
    double bestNorm=initialNorm;
    std::cout << std::setprecision(15)
              << "\n========== SPECTRALLY PRECONDITIONED BFGS2 ==========\n"
              << "Initial E = " << bestE << ", physical |grad| = " << initialNorm
              << ", tolerance = " << tolerance << '\n';
    if (initialNorm<=tolerance) {
        std::cout << "Already converged; no Hessian required.\n";
        return true;
    }
    const double step=5.e-5;
    std::cout << "Hessian finite-difference step = " << step << '\n';
    for (size_t j=0;j<n;++j) {
        const double a=gsl_vector_get(base.get(),j);
        gsl_vector_set(work.get(),j,a+step);
        full->df(work.get(),full->params,gp.get());
        gsl_vector_set(work.get(),j,a-step);
        full->df(work.get(),full->params,gm.get());
        gsl_vector_set(work.get(),j,a);
        if (!finite(gp.get()) || !finite(gm.get())) return fail("non-finite Hessian column");
        for (size_t i=0;i<n;++i)
            gsl_matrix_set(H.get(),i,j,(gsl_vector_get(gp.get(),i)-gsl_vector_get(gm.get(),i))/(2.0*step));
        if ((j+1)%50==0 || j+1==n)
            std::cout << "  Hessian columns: " << j+1 << '/' << n << '\n';
    }
    full->f(state,full->params);
    double asym2=0.0, norm2=0.0;
    for (size_t i=0;i<n;++i) for (size_t j=0;j<n;++j) {
        double a=gsl_matrix_get(H.get(),i,j), b=gsl_matrix_get(H.get(),j,i);
        asym2+=(a-b)*(a-b); norm2+=a*a;
    }
    if (!(norm2>0.0) || !std::isfinite(norm2)) return fail("invalid Hessian norm");
    std::cout << "Relative Hessian asymmetry = " << std::sqrt(asym2/norm2) << '\n';
    for (size_t i=0;i<n;++i) for (size_t j=i+1;j<n;++j) {
        double a=0.5*(gsl_matrix_get(H.get(),i,j)+gsl_matrix_get(H.get(),j,i));
        gsl_matrix_set(H.get(),i,j,a); gsl_matrix_set(H.get(),j,i,a);
    }
    int status=gsl_eigen_symmv(H.get(),eval.get(),P.get(),ws.get());
    if (status || !finite(eval.get())) return fail("eigendecomposition failed");
    double largest=0.0, smallest=0.0;
    for (size_t i=0;i<n;++i) {
        double lam=gsl_vector_get(eval.get(),i);
        largest=std::fmax(largest,std::fabs(lam));
        if (i==0 || lam<smallest) smallest=lam;
    }
    if (!(largest>0.0)) return fail("zero Hessian spectrum");
    // Absolute eigenvalues keep P invertible and positive in its scaling,
    // even away from a minimum. Regularization caps amplification of soft
    // or rigid modes. Normalize the largest singular value of P to <= 1.
    const double floor=1.e-5*largest;
    if (!(floor>0.0)) return fail("invalid spectral floor");
    size_t nNegative=0,nClipped=0;
    for (size_t j=0;j<n;++j) {
        double lam=gsl_vector_get(eval.get(),j);
        if (lam < -floor) ++nNegative;
        if (std::fabs(lam)<floor) ++nClipped;
        double s=std::sqrt(floor/std::fmax(std::fabs(lam),floor));
        gsl_vector_set(scale.get(),j,s);
        for (size_t i=0;i<n;++i)
            gsl_matrix_set(P.get(),i,j,gsl_matrix_get(P.get(),i,j)*s);
    }
    std::cout << "Smallest Hessian eigenvalue = " << smallest
              << "\nLargest absolute eigenvalue = " << largest
              << "\nSpectral floor = " << floor
              << "\nNegative eigenvalues below -floor = " << nNegative
              << "\nModes clipped by floor = " << nClipped << '\n';
    Coordinates r{full,base.get(),P.get(),x.get(),g.get()};
    gsl_multimin_function_fdf fun;
    fun.n=n; fun.f=&f; fun.df=&df; fun.fdf=&fdf; fun.params=&r;
    Opt opt(gsl_multimin_fdfminimizer_alloc(gsl_multimin_fdfminimizer_vector_bfgs2,n),
            &gsl_multimin_fdfminimizer_free);
    if (!opt) return fail("BFGS allocation failed");
    status=gsl_multimin_fdfminimizer_set(opt.get(),&fun,z.get(),0.01,0.1);
    if (status || !finite(opt->gradient)) return fail("BFGS initialization failed");
    std::ofstream history(verticesFileName+".preconditioned.csv");
    history << std::setprecision(17) << "iteration,energy,physical_gradient,best_energy,status\n";
    history << "0," << bestE << ',' << initialNorm << ',' << bestE << ",0\n";
    const double normCheck=physicalNorm(opt->gradient,scale.get());
    std::cout << "Physical gradient norm check = " << normCheck << '\n';
    if (!std::isfinite(normCheck) || std::fabs(normCheck-initialNorm)>1.e-6*std::fmax(initialNorm,1.e-15))
        return fail("transformed gradient failed physical norm check");
    int iterations=0, restarts=0;
    const char* reason="iteration budget exhausted";
    for (;iterations<maxIterations;) {
        status=gsl_multimin_fdfminimizer_iterate(opt.get());
        ++iterations;
        performedIterations=iterations;
        double ng=physicalNorm(opt->gradient,scale.get());
        double e=opt->f;
        if (std::isfinite(e) && std::isfinite(ng) && finite(opt->x) &&
            (e<bestE || (e==bestE && ng<bestNorm))) {
            lift(opt->x,r);
            gsl_vector_memcpy(best.get(),r.x);
            bestE=e; bestNorm=ng;
        }
        history << iterations << ',' << e << ',' << ng << ',' << bestE << ',' << status << '\n';
        if (iterations%100==0 || iterations==1)
            std::cout << "  iter " << iterations << ": E = " << e
                      << ", physical |grad| = " << ng << ", best E = " << bestE << '\n';
        if (!std::isfinite(e) || !std::isfinite(ng) || !finite(opt->x)) {
            reason="non-finite optimizer state"; break;
        }
        if (ng<=tolerance) { reason="physical gradient tolerance reached"; break; }
        if (status==GSL_ENOPROG && restarts<5 && iterations<maxIterations) {
            ++restarts;
            gsl_vector_memcpy(restart.get(),opt->x);
            std::cout << "  BFGS restart " << restarts << "/5 at iter " << iterations << '\n';
            status=gsl_multimin_fdfminimizer_set(opt.get(),&fun,restart.get(),0.01,0.1);
            if (!status) continue;
        }
        if (status) { reason=gsl_strerror(status); break; }
    }
    // Recompute objective and ORIGINAL physical gradient at retained state.
    gsl_vector_memcpy(state,best.get());
    double finalE=full->f(state,full->params);
    full->df(state,full->params,g.get());
    double finalNorm=gsl_blas_dnrm2(g.get());
    full->f(state,full->params);
    std::cout << "Termination: " << reason
              << "\nIterations = " << iterations << ", restarts = " << restarts
              << "\nFinal retained E = " << finalE
              << "\nFinal physical |grad| = " << finalNorm
              << "\nTolerance = " << tolerance
              << "\nStrict convergence of retained state: " << (finalNorm<=tolerance?"YES":"NO")
              << "\n========== END SPECTRALLY PRECONDITIONED BFGS2 ==========\n\n";
    if (finalNorm>tolerance) auditDescent(full,state,P.get());
    return true;
}
// One optional Hessian refresh at the retained state. Both passes share
// the original unrestricted iteration budget; no physical parameters change.
inline bool run(gsl_multimin_function_fdf* full, gsl_vector* state,
                double tolerance, int maxIterations,
                const std::string& verticesFileName) {
    int firstIterations=0, secondIterations=0;
    if (!runPass(full,state,tolerance,maxIterations,verticesFileName,firstIterations))
        return false;
    auto g=vec(state->size);
    if (!g) return true;
    full->df(state,full->params,g.get());
    const double norm=gsl_blas_dnrm2(g.get());
    full->f(state,full->params);
    const int remaining=maxIterations-firstIterations;
    if (remaining>0 && std::isfinite(norm) && norm>tolerance) {
        std::cout << "\n========== SPECTRAL HESSIAN REFRESH ==========\n"
                  << "First-pass iterations = " << firstIterations << '\n'
                  << "Physical gradient before refresh = " << norm << '\n'
                  << "Remaining iteration budget = " << remaining << '\n';
        if (!runPass(full,state,tolerance,remaining,verticesFileName+".refresh",secondIterations))
            std::cout << "Refresh setup failed; retaining first-pass state.\n";
        std::cout << "Total unrestricted iterations = "
                  << firstIterations+secondIterations << '\n'
                  << "========== END SPECTRAL HESSIAN REFRESH ==========\n";
    } else {
        std::cout << "Total unrestricted iterations = " << firstIterations << '\n';
    }
    return true;
}
} // namespace shell_spectral_preconditioner
#endif

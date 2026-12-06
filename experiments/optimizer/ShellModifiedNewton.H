#ifndef SHELL_MODIFIED_NEWTON_H
#define SHELL_MODIFIED_NEWTON_H

#include "NonEuclideanShell.H"
#include "ShellArmijoSpectralPreconditioner.H"
#include <vector>
#include <set>
#include <limits>

// Experimental dense, safeguarded Newton polishing for a free shell.
// Reuses the existing Armijo BFGS passes without changing their settings.
namespace shell_modified_newton {
using shell_spectral_preconditioner::vec;
using shell_spectral_preconditioner::mat;
using shell_spectral_preconditioner::Eig;
using shell_spectral_preconditioner::finite;
using shell_spectral_preconditioner::ErrorHandlerGuard;
using Array = std::vector<double>;

inline double dot(const Array& a, const Array& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i]*b[i];
    return s;
}

inline double norm(const Array& a) { return std::sqrt(dot(a,a)); }

// Build an orthonormal basis for the infinitesimal rigid motions
// at the *one fixed configuration* where we evaluate the Hessian.
inline std::vector<Array> rigidBasis(const gsl_vector* x) {
    const size_t n = x->size, nodes = n/3;
    double center[3] = {0.0,0.0,0.0};
    for (size_t i=0; i<nodes; ++i)
        for (size_t j=0; j<3; ++j)
            center[j] += gsl_vector_get(x,3*i+j)/double(nodes);
    std::vector<Array> modes(6, Array(n,0.0)), basis;
    for (size_t i=0; i<nodes; ++i) {
        double a=gsl_vector_get(x,3*i)-center[0];
        double b=gsl_vector_get(x,3*i+1)-center[1];
        double c=gsl_vector_get(x,3*i+2)-center[2];
        modes[0][3*i]=1.0;
        modes[1][3*i+1]=1.0;
        modes[2][3*i+2]=1.0;
        // e_x cross r, e_y cross r, e_z cross r
        modes[3][3*i+1]=-c; modes[3][3*i+2]=b;
        modes[4][3*i]=c; modes[4][3*i+2]=-a;
        modes[5][3*i]=-b; modes[5][3*i+1]=a;
    }
    for (Array v : modes) {
        const double original = norm(v);
        if (!(original>0.0)) continue;
        for (int pass=0; pass<2; ++pass)
            for (const Array& q : basis) {
                double d=dot(q,v);
                for (size_t i=0;i<n;++i) v[i]-=d*q[i];
            }
        const double length=norm(v);
        if (length <= 1.e-12*original) continue;
        for (double& a : v) a/=length;
        basis.push_back(v);
    }
    return basis;
}

inline void project(Array& v, const std::vector<Array>& basis) {
    for (const Array& q : basis) {
        double d=dot(v,q);
        for (size_t i=0;i<v.size();++i) v[i]-=d*q[i];
    }
}


inline bool allFree(NonEuclideanShell& lattice, const gsl_vector* x) {
    const auto& faces=lattice.getFaces();
    std::set<const Node*> nodes;
    for (int i=0;i<faces.length();++i) for (int j=0;j<3;++j) {
        const Node* node=faces(i)->node(j);
        if (!node || node->fixed()!=-2) return false;
        nodes.insert(node);
    }
    return nodes.size()>=3 && 3*nodes.size()==x->size &&
        x->size==static_cast<size_t>(lattice.SizeOfOptimizationProblem());
}

inline void projectGsl(gsl_vector* v, const std::vector<Array>& basis) {
    Array a(v->size);
    for (size_t i=0;i<v->size;++i) a[i]=gsl_vector_get(v,i);
    project(a,basis);
    for (size_t i=0;i<v->size;++i) gsl_vector_set(v,i,a[i]);
}

// Checkpoint of the original-coordinate state, not a rounded plotting dump.
inline void checkpoint(const std::string& path,const gsl_vector* x) {
    std::ofstream out(path);
    if (!out) { std::cerr << "Cannot write checkpoint: " << path << '\n'; return; }
    out << std::setprecision(17) << x->size << '\n';
    for (size_t i=0;i<x->size;++i) out << gsl_vector_get(x,i) << '\n';
}

// Every accepted step has strictly lower *actual* elastic energy. Rigid
// modes are removed in the tangent space at each current configuration.
// Recompute the full physical gradient after each acceptance and at exit.
inline int polish(NonEuclideanShell& lattice, gsl_multimin_function_fdf* full,
                  gsl_vector* state, double tolerance, int budget,
                  const std::string& verticesFileName) {
    const size_t n=state->size;
    if (budget<=0 || n>1500 || !allFree(lattice,state)) {
        std::cout << "Newton skipped: requires all-free shell, positive budget and <=1500 DOFs.\n";
        return 0;
    }
    ErrorHandlerGuard guard;
    auto work=vec(n), gp=vec(n), gm=vec(n), g=vec(n), pg=vec(n),
         d=vec(n), trial=vec(n), gt=vec(n), eval=vec(n), coeff=vec(n);
    auto H=mat(n), V=mat(n);
    Eig ws(gsl_eigen_symmv_alloc(n),&gsl_eigen_symmv_free);
    if (!work || !gp || !gm || !g || !pg || !d || !trial || !gt ||
        !eval || !coeff || !H || !V || !ws) {
        std::cerr << "Newton allocation failed; retaining original state.\n";
        return 0;
    }
    double E=full->f(state,full->params);
    full->df(state,full->params,g.get());
    full->f(state,full->params);
    if (!std::isfinite(E) || !finite(g.get())) return 0;
    const double startNorm=gsl_blas_dnrm2(g.get());
    const double step=5.e-5, relativeFloor=1.e-8, c1=1.e-4;
    const int maxNewton=(budget<6?budget:6);
    int attempted=0, accepted=0;
    const char* reason="Newton Hessian-build budget exhausted";
    std::ofstream history(verticesFileName+".newton.csv");
    history << std::setprecision(17) << "iteration,energy,physical_gradient,min_physical_eigenvalue,max_physical_eigenvalue,floor,alpha,model_ratio\n";
    history << "0," << E << ',' << startNorm << ",,,,,\n";
    checkpoint(verticesFileName+".before_newton_state.txt",state);
    std::cout << std::setprecision(15)
              << "\n========== MODIFIED NEWTON POLISHING ==========\n"
              << "Initial E = " << E << ", physical |grad| = " << startNorm
              << "\nTolerance = " << tolerance << "\nHessian-build budget = " << maxNewton
              << "\nHessian finite-difference step = " << step
              << "\nRelative spectral floor = " << relativeFloor << '\n';
    for (int k=0;k<maxNewton;++k) {
        const double ng=gsl_blas_dnrm2(g.get());
        if (ng<=tolerance) { reason="physical gradient tolerance reached"; break; }
        const auto basis=rigidBasis(state);
        if (basis.size()!=6) { reason="expected six independent rigid modes"; break; }
        // Build Hessian at the retained state.
        ++attempted;
        std::cout << "\nNewton iteration " << attempted << ": E = " << E
                  << ", physical |grad| = " << ng << '\n';
        gsl_vector_memcpy(work.get(),state);
        bool valid=true;
        for (size_t j=0;j<n;++j) {
            const double a=gsl_vector_get(state,j);
            gsl_vector_set(work.get(),j,a+step);
            full->df(work.get(),full->params,gp.get());
            gsl_vector_set(work.get(),j,a-step);
            full->df(work.get(),full->params,gm.get());
            gsl_vector_set(work.get(),j,a);
            if (!finite(gp.get()) || !finite(gm.get())) { valid=false; break; }
            for (size_t i=0;i<n;++i) {
                const double h=(gsl_vector_get(gp.get(),i)-gsl_vector_get(gm.get(),i))/(2.*step);
                if (!std::isfinite(h)) { valid=false; break; }
                gsl_matrix_set(H.get(),i,j,h);
            }
            if (!valid) break;
            if ((j+1)%100==0 || j+1==n)
                std::cout << "  Hessian columns: " << j+1 << '/' << n << '\n';
        }
        full->f(state,full->params);
        if (!valid) { reason="non-finite Hessian"; break; }
        // Q H Q for orthogonal projection Q off rigid motions.
        Array line(n);
        for (size_t j=0;j<n;++j) {
            for (size_t i=0;i<n;++i) line[i]=gsl_matrix_get(H.get(),i,j);
            project(line,basis);
            for (size_t i=0;i<n;++i) gsl_matrix_set(H.get(),i,j,line[i]);
        }
        for (size_t i=0;i<n;++i) {
            for (size_t j=0;j<n;++j) line[j]=gsl_matrix_get(H.get(),i,j);
            project(line,basis);
            for (size_t j=0;j<n;++j) gsl_matrix_set(H.get(),i,j,line[j]);
        }
        double asym2=0., norm2=0.;
        for (size_t i=0;i<n;++i) for (size_t j=0;j<n;++j) {
            const double a=gsl_matrix_get(H.get(),i,j), b=gsl_matrix_get(H.get(),j,i);
            asym2+=(a-b)*(a-b); norm2+=a*a;
        }
        if (!(norm2>0.) || !std::isfinite(norm2) || !std::isfinite(asym2)) {
            reason="invalid Hessian norm"; break;
        }
        for (size_t i=0;i<n;++i) for (size_t j=i+1;j<n;++j) {
            const double a=.5*(gsl_matrix_get(H.get(),i,j)+gsl_matrix_get(H.get(),j,i));
            gsl_matrix_set(H.get(),i,j,a); gsl_matrix_set(H.get(),j,i,a);
        }
        // Move the six rigid eigenvalues beyond the physical spectrum.
        double bound=0.;
        for (size_t i=0;i<n;++i) {
            double row=0.;
            for (size_t j=0;j<n;++j) row+=std::fabs(gsl_matrix_get(H.get(),i,j));
            bound=std::fmax(bound,row);
        }
        if (!(bound>0.) || !std::isfinite(bound)) { reason="invalid Hessian bound"; break; }
        const double shift=2.*bound;
        for (const Array& q:basis) for (size_t i=0;i<n;++i) for (size_t j=0;j<n;++j)
            gsl_matrix_set(H.get(),i,j,gsl_matrix_get(H.get(),i,j)+shift*q[i]*q[j]);
        if (gsl_eigen_symmv(H.get(),eval.get(),V.get(),ws.get()) || !finite(eval.get()) ||
            gsl_eigen_symmv_sort(eval.get(),V.get(),GSL_EIGEN_SORT_VAL_ASC)) {
            reason="Hessian eigensolver failed"; break;
        }
        const size_t nphys=n-basis.size();
        const double smallest=gsl_vector_get(eval.get(),0), largest=gsl_vector_get(eval.get(),nphys-1);
        const double scale=std::fmax(std::fabs(smallest),std::fabs(largest));
        const double floor=relativeFloor*scale;
        bool rigidOK=true;
        for (size_t j=nphys;j<n;++j)
            if (std::fabs(gsl_vector_get(eval.get(),j)-shift)>1.e-7*shift) rigidOK=false;
        if (!rigidOK || !(floor>0.) || !std::isfinite(floor)) {
            reason="unexpected rigid spectrum or invalid floor"; break;
        }
        gsl_vector_memcpy(pg.get(),g.get()); projectGsl(pg.get(),basis);
        gsl_blas_dgemv(CblasTrans,1.,V.get(),pg.get(),0.,coeff.get());
        // Modified Newton step: replace negative and excessively small
        // physical eigenvalues by a positive floor; zero rigid coefficients.
        size_t clipped=0;
        for (size_t j=0;j<n;++j) {
            const double lam=gsl_vector_get(eval.get(),j);
            if (j<nphys && lam<floor) ++clipped;
            const double a=(j<nphys ? -gsl_vector_get(coeff.get(),j)/std::fmax(lam,floor) : 0.);
            gsl_vector_set(coeff.get(),j,a);
        }
        gsl_blas_dgemv(CblasNoTrans,1.,V.get(),coeff.get(),0.,d.get());
        projectGsl(d.get(),basis);
        if (!finite(d.get())) { reason="non-finite Newton direction"; break; }
        // Cap max per-node motion at 10% of the mean edge length.
        const double ell=lattice.meanEdgeLength();
        double maxDisp=0.;
        for (size_t i=0;i<n;i+=3) {
            const double a=gsl_vector_get(d.get(),i), b=gsl_vector_get(d.get(),i+1), c=gsl_vector_get(d.get(),i+2);
            maxDisp=std::fmax(maxDisp,std::hypot(std::hypot(a,b),c));
        }
        if (!(ell>0.) || !std::isfinite(ell) || !(maxDisp>0.) || !std::isfinite(maxDisp)) {
            reason="invalid Newton displacement"; break;
        }
        const double cap=.1*ell;
        double alpha=std::fmin(1.,cap/maxDisp), slope=0.;
        gsl_blas_ddot(g.get(),d.get(),&slope);
        std::cout << "  Hessian asymmetry = " << std::sqrt(asym2/norm2)
                  << "\n  Physical eigenvalue range = [" << smallest << ", " << largest << "]"
                  << "\n  Physical modes clipped = " << clipped << ", floor = " << floor
                  << "\n  Newton directional slope = " << slope
                  << "\n  Raw max nodal displacement = " << maxDisp << ", cap = " << cap << '\n';
        if (!(slope<0.) || !std::isfinite(slope)) { reason="Newton direction not descent"; break; }
        // True quadratic model curvature from the unclipped Hessian spectrum.
        double curvature=0.;
        gsl_blas_dgemv(CblasTrans,1.,V.get(),d.get(),0.,coeff.get());
        for (size_t j=0;j<nphys;++j) {
            const double a=gsl_vector_get(coeff.get(),j);
            curvature+=gsl_vector_get(eval.get(),j)*a*a;
        }
        bool ok=false;
        double nextE=E, ratio=std::numeric_limits<double>::quiet_NaN();
        for (int bt=0;bt<40;++bt,alpha*=.5) {
            gsl_vector_memcpy(trial.get(),state);
            gsl_blas_daxpy(alpha,d.get(),trial.get());
            if (!finite(trial.get())) continue;
            nextE=full->f(trial.get(),full->params);
            if (!std::isfinite(nextE) || !(nextE<E) || nextE>E+c1*alpha*slope) continue;
            full->df(trial.get(),full->params,gt.get());
            if (!finite(gt.get())) continue;
            const double prediction=-(alpha*slope+.5*alpha*alpha*curvature);
            if (prediction>0.) ratio=(E-nextE)/prediction;
            ok=true; break;
        }
        if (!ok) { full->f(state,full->params); reason="Newton backtracking failed"; break; }
        const double delta=nextE-E;
        gsl_vector_memcpy(state,trial.get()); gsl_vector_memcpy(g.get(),gt.get());
        E=full->f(state,full->params); ++accepted;
        const double nextNorm=gsl_blas_dnrm2(g.get());
        std::cout << "  Accepted alpha = " << alpha << ", dE = " << delta
                  << "\n  Actual/predicted decrease = " << ratio
                  << "\n  Retained E = " << E << ", physical |grad| = " << nextNorm << '\n';
        history << attempted << ',' << E << ',' << nextNorm << ',' << smallest << ',' << largest
                << ',' << floor << ',' << alpha << ',' << ratio << '\n';
        checkpoint(verticesFileName+".newton_state.txt",state);
        if (nextNorm<=tolerance) { reason="physical gradient tolerance reached"; break; }
    }
    E=full->f(state,full->params); full->df(state,full->params,g.get()); full->f(state,full->params);
    const double finalNorm=gsl_blas_dnrm2(g.get());
    checkpoint(verticesFileName+".newton_state.txt",state);
    std::cout << "Termination: " << reason << "\nHessian builds = " << attempted
              << ", accepted Newton steps = " << accepted
              << "\nFinal retained E = " << E << "\nFinal physical |grad| = " << finalNorm
              << "\nTolerance = " << tolerance
              << "\nStrict convergence of retained state: " << (finite(g.get()) && finalNorm<=tolerance?"YES":"NO")
              << "\n========== END MODIFIED NEWTON POLISHING ==========\n";
    return attempted;
}

inline bool run(NonEuclideanShell& lattice, gsl_multimin_function_fdf* full,
                gsl_vector* state, double tolerance, int maxIterations,
                const std::string& verticesFileName) {
    if (!full || !state || full->n!=state->size || maxIterations<=0 ||
        !std::isfinite(tolerance) || tolerance<=0.) return false;
    int first=0, second=0;
    // Reproduce both existing Armijo passes with the same settings.
    if (!shell_spectral_preconditioner::runPass(full,state,tolerance,maxIterations,verticesFileName,first))
        return false;
    auto g=vec(state->size);
    if (!g) return true;
    full->df(state,full->params,g.get()); full->f(state,full->params);
    if (maxIterations>first && finite(g.get()) && gsl_blas_dnrm2(g.get())>tolerance) {
        std::cout << "\n========== SPECTRAL HESSIAN REFRESH ==========\n"
                  << "First-pass iterations = " << first << '\n';
        if (!shell_spectral_preconditioner::runPass(full,state,tolerance,maxIterations-first,
                                                  verticesFileName+".refresh",second))
            std::cout << "Refresh setup failed; retaining first-pass state.\n";
        std::cout << "========== END SPECTRAL HESSIAN REFRESH ==========\n";
    }
    full->df(state,full->params,g.get()); full->f(state,full->params);
    int newton=0;
    if (finite(g.get()) && gsl_blas_dnrm2(g.get())>tolerance && maxIterations>first+second)
        newton=polish(lattice,full,state,tolerance,maxIterations-first-second,verticesFileName);
    std::cout << "Total unrestricted iterations/attempts = " << first+second+newton
              << " (BFGS/fallback = " << first+second << ", Newton = " << newton << ")\n";
    return true;
}
} // namespace shell_modified_newton
#endif

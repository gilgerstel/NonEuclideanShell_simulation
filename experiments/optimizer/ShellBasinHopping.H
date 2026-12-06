#ifndef SHELL_BASIN_HOPPING_H
#define SHELL_BASIN_HOPPING_H

#include "NonEuclideanShell.H"
#include <gsl/gsl_eigen.h>
#include <gsl/gsl_multimin.h>
#include <gsl/gsl_blas.h>
#include <memory>
#include <set>
#include <gsl/gsl_errno.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <utility>

// Experimental global search for an unconstrained, completely free shell.
// Reuses the physical Hessian construction from ShellHessianDiagnostic.H.
// The elastic objective is unchanged; only the search strategy changes.
namespace shell_basin_hopping {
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

struct Spectrum {
    Array eigenvalues;
    Array softest;
    std::vector<Array> lowModes;
    double asymmetry;
    double rigidShift;
};

inline Spectrum spectrum(NonEuclideanShell& lattice, const gsl_vector* x,
                         double step, const std::vector<Array>& basis) {
    const size_t n=x->size;
    Array h(n*n,0.0), gp(n), gm(n), work(n);
    for (size_t i=0;i<n;++i) work[i]=gsl_vector_get(x,i);
    gsl_vector_view w=gsl_vector_view_array(work.data(),n);
    gsl_vector_view p=gsl_vector_view_array(gp.data(),n);
    gsl_vector_view m=gsl_vector_view_array(gm.data(),n);
    std::cout << "\nHessian finite-difference step = " << step << std::endl;
    for (size_t j=0;j<n;++j) {
        double original=work[j];
        work[j]=original+step;
        lattice.getEnergyGradientSparse(&w.vector,&p.vector);
        work[j]=original-step;
        lattice.getEnergyGradientSparse(&w.vector,&m.vector);
        work[j]=original;
        for (size_t i=0;i<n;++i) {
            double value=(gp[i]-gm[i])/(2.0*step);
            if (!std::isfinite(value)) {
                lattice.setPositionVector(x);
                throw std::runtime_error("Non-finite Hessian entry");
            }
            h[i*n+j]=value;
        }
        if ((j+1)%50==0 || j+1==n)
            std::cout << "  Hessian columns: " << j+1 << "/" << n << std::endl;
    }
    lattice.setPositionVector(x);

    // Project on both sides onto the physical tangent space: P H P.
    // This is needed because the production gradient is itself projected
    // at each perturbed configuration. At a stationary point the
    // projected derivative on the physical tangent space is the Hessian;
    // for an invariant objective, P(dP)P=0 also removes the derivative
    // of the projection on this space (up to numerical gradient error).
    Array line(n);
    for (size_t j=0;j<n;++j) {
        for (size_t i=0;i<n;++i) line[i]=h[i*n+j];
        project(line,basis);
        for (size_t i=0;i<n;++i) h[i*n+j]=line[i];
    }
    for (size_t i=0;i<n;++i) {
        for (size_t j=0;j<n;++j) line[j]=h[i*n+j];
        project(line,basis);
        for (size_t j=0;j<n;++j) h[i*n+j]=line[j];
    }
    double asym2=0.0, scale2=0.0;
    for (size_t i=0;i<n;++i)
        for (size_t j=0;j<n;++j) {
            double a=h[i*n+j], b=h[j*n+i];
            asym2+=(a-b)*(a-b); scale2+=a*a;
        }
    double asymmetry=scale2>0.0 ? std::sqrt(asym2/scale2) : 0.0;
    for (size_t i=0;i<n;++i)
        for (size_t j=i+1;j<n;++j) {
            double a=0.5*(h[i*n+j]+h[j*n+i]);
            h[i*n+j]=a; h[j*n+i]=a;
        }
    // Shift ONLY the 6 rigid eigenvalues above the physical spectrum.
    // The max absolute row sum bounds all eigenvalue magnitudes.
    double bound=0.0;
    for (size_t i=0;i<n;++i) {
        double row=0.0;
        for (size_t j=0;j<n;++j) row+=std::fabs(h[i*n+j]);
        if (row>bound) bound=row;
    }
    const double shift=2.0*bound+1.e-12;
    for (const Array& q : basis)
        for (size_t i=0;i<n;++i)
            for (size_t j=0;j<n;++j) h[i*n+j]+=shift*q[i]*q[j];

    Array vals(n), vectors(n*n);
    gsl_matrix_view matrix=gsl_matrix_view_array(h.data(),n,n);
    gsl_matrix_view evec=gsl_matrix_view_array(vectors.data(),n,n);
    gsl_vector_view eval=gsl_vector_view_array(vals.data(),n);
    gsl_eigen_symmv_workspace* ws=gsl_eigen_symmv_alloc(n);
    if (!ws) throw std::runtime_error("Cannot allocate eigensolver");
    int status=gsl_eigen_symmv(&matrix.matrix,&eval.vector,&evec.matrix,ws);
    gsl_eigen_symmv_free(ws);
    if (status != GSL_SUCCESS) throw std::runtime_error("Hessian eigensolver failed");
    status=gsl_eigen_symmv_sort(&eval.vector,&evec.matrix,GSL_EIGEN_SORT_VAL_ASC);
    if (status != GSL_SUCCESS) throw std::runtime_error("Hessian eigenvalue sort failed");

    const size_t physical=n-basis.size();
    Array softest(n);
    for (size_t i=0;i<n;++i) softest[i]=gsl_matrix_get(&evec.matrix,i,0);
    project(softest,basis);
    double length=norm(softest);
    if (!(length>0.0)) throw std::runtime_error("Soft mode is not physical");
    for (double& a : softest) a/=length;
    std::cout << "  relative Hessian asymmetry (before symmetrizing) = "
              << asymmetry << '\n';
    std::cout << "  physical DOFs = " << physical << '\n';
    std::cout << "  lowest physical eigenvalues:\n";
    for (size_t i=0;i<physical && i<12;++i)
        std::cout << "    " << i+1 << ": " << vals[i] << '\n';
    std::cout << "  largest physical eigenvalue = " << vals[physical-1] << '\n';
    std::cout << "  shifted rigid eigenvalues (expected " << shift << "):\n";
    for (size_t i=physical;i<n;++i) std::cout << "    " << vals[i] << '\n';
    std::vector<Array> lowModes;
    for (size_t j=0;j<std::min<size_t>(physical,3);++j) {
        Array mode(n);
        for (size_t i=0;i<n;++i) mode[i]=gsl_matrix_get(&evec.matrix,i,j);
        project(mode,basis);
        double len=norm(mode);
        if (!(len>0.0)) throw std::runtime_error("Invalid physical mode");
        for (double& a : mode) a/=len;
        lowModes.push_back(mode);
    }
    vals.resize(physical);
    return Spectrum{vals,softest,lowModes,asymmetry,shift};
}

// A finite budget, deterministic and independent of the target curvature.
struct Settings {
    int maxRounds = 2;
    int maxLocalIterations = 800;
    int maxLocalRestarts = 2;
    double initialStep = 0.01;
    double lineSearchTolerance = 0.1;
    double hessianStep = 5.e-5;
    double relativeEnergyImprovement = 1.e-6;
    // Maximum displacement of one node, in units of mean nearest-neighbor
    // distance. Both signs of each of the three soft modes are tested.
    std::vector<double> kickFactors = {0.5, 1.0, 2.0};
};

struct ErrorHandlerGuard {
    gsl_error_handler_t* old;
    ErrorHandlerGuard() : old(gsl_set_error_handler_off()) {}
    ~ErrorHandlerGuard() { gsl_set_error_handler(old); }
};

inline Array copyState(const gsl_vector* x) {
    Array out(x->size);
    for (size_t i=0;i<x->size;++i) out[i]=gsl_vector_get(x,i);
    return out;
}

inline void verifyAllFree(NonEuclideanShell& lattice, const gsl_vector* x) {
    // Every mesh node must occur as a triangle vertex, and all must be free.
    // Refuse a constrained or unrecognized optimization layout.
    const auto& faces=lattice.getFaces();
    std::set<const Node*> nodes;
    for (int i=0;i<faces.length();++i) {
        for (int j=0;j<3;++j) {
            const Node* node=faces(i)->node(j);
            if (!node || node->fixed()!=-2)
                throw std::runtime_error("Basin hopping needs all-free mesh nodes");
            nodes.insert(node);
        }
    }
    if (nodes.size()<3 || 3*nodes.size()!=x->size ||
        x->size!=static_cast<size_t>(lattice.SizeOfOptimizationProblem()))
        throw std::runtime_error("Unexpected optimization vector layout");
}

struct Trial {
    Array x;
    double energy;
    double gradientNorm;
    int iterations;
    int status;
};

// Minimize one perturbed shape using exactly the original objective callbacks.
// Preserve the best finite-energy iterate even if GSL stops early.
inline Trial relax(NonEuclideanShell& lattice, gsl_multimin_function_fdf* func,
                   Array start, double gradientTolerance, const Settings& cfg) {
    const size_t n=start.size();
    gsl_vector_view sv=gsl_vector_view_array(start.data(),n);
    Trial best{start,lattice.getEnergy(&sv.vector),
               std::numeric_limits<double>::infinity(),0,GSL_CONTINUE};
    if (!std::isfinite(best.energy)) return best;
    using OptimizerPtr=std::unique_ptr<gsl_multimin_fdfminimizer,
                                     decltype(&gsl_multimin_fdfminimizer_free)>;
    OptimizerPtr opt(gsl_multimin_fdfminimizer_alloc(
        gsl_multimin_fdfminimizer_vector_bfgs2,n),
        &gsl_multimin_fdfminimizer_free);
    if (!opt) throw std::runtime_error("Cannot allocate local BFGS optimizer");
    int restarts=0;
    int status=gsl_multimin_fdfminimizer_set(opt.get(),func,&sv.vector,
                                           cfg.initialStep,cfg.lineSearchTolerance);
    int iterations=0;
    while (status==GSL_SUCCESS && iterations<cfg.maxLocalIterations) {
        const double gn=gsl_blas_dnrm2(opt->gradient);
        if (!std::isfinite(gn)) { status=GSL_EBADFUNC; break; }
        if (gn<=gradientTolerance) break;
        status=gsl_multimin_fdfminimizer_iterate(opt.get());
        ++iterations;
        // Re-evaluate the true objective at the optimizer's accepted x.
        const double e=lattice.getEnergy(opt->x);
        if (std::isfinite(e) && e<best.energy) {
            best.x=copyState(opt->x);
            best.energy=e;
        }
        if (!std::isfinite(e)) { status=GSL_EBADFUNC; break; }
        if (status==GSL_ENOPROG && restarts<cfg.maxLocalRestarts) {
            ++restarts;
            // Make a separate input vector; never alias optimizer storage.
            Array restart=best.x;
            gsl_vector_view rv=gsl_vector_view_array(restart.data(),n);
            status=gsl_multimin_fdfminimizer_set(opt.get(),func,&rv.vector,
                                               cfg.initialStep,cfg.lineSearchTolerance);
        }
    }
    best.iterations=iterations;
    best.status=status;
    gsl_vector_view bv=gsl_vector_view_array(best.x.data(),n);
    Array g(n);
    gsl_vector_view gv=gsl_vector_view_array(g.data(),n);
    lattice.getEnergyGradientSparse(&bv.vector,&gv.vector);
    best.gradientNorm=norm(g);
    best.energy=lattice.getEnergy(&bv.vector);
    return best;
}

inline double maxNodeNorm(const Array& v) {
    double m=0.0;
    for (size_t i=0;i<v.size();i+=3)
        m=std::fmax(m,std::sqrt(v[i]*v[i]+v[i+1]*v[i+1]+v[i+2]*v[i+2]));
    return m;
}

// Run after ordinary BFGS. Output x is updated only to a verified lower-energy
// candidate. The caller must not reuse the old optimizer's f/gradient/history.
// All material/adjustment parameters must be held fixed throughout this stage.
inline void run(NonEuclideanShell& lattice, gsl_multimin_function_fdf* func,
                gsl_vector* x, double gradientTolerance,
                const Settings& cfg=Settings{}) {
    verifyAllFree(lattice,x);
    if (!func || func->n!=x->size || !(gradientTolerance>0.0))
        throw std::runtime_error("Invalid basin hopping arguments");
    ErrorHandlerGuard guard;
    const size_t n=x->size;
    Array best=copyState(x);
    double bestE=lattice.getEnergy(x);
    if (!std::isfinite(bestE)) throw std::runtime_error("Non-finite incumbent energy");
    int attempts=0, accepted=0;
    std::cout << "\n========== HESSIAN-GUIDED BASIN HOPPING ==========\n"
              << "Initial incumbent energy = " << bestE << std::endl;
    try {
        for (int round=0;round<cfg.maxRounds;++round) {
            gsl_vector_view bv=gsl_vector_view_array(best.data(),n);
            lattice.setPositionVector(&bv.vector);
            const auto basis=rigidBasis(&bv.vector);
            if (basis.size()!=6) throw std::runtime_error("Expected six rigid modes");
            const double ell=lattice.meanEdgeLength();
            if (!std::isfinite(ell) || !(ell>0.0))
                throw std::runtime_error("Invalid mesh length scale");
            std::cout << "\nRound " << round+1 << "/" << cfg.maxRounds
                      << ": E = " << bestE << ", mesh length scale = " << ell << std::endl;
            const Spectrum spec=spectrum(lattice,&bv.vector,cfg.hessianStep,basis);
            bool improved=false;
            // Try increasing amplitudes. Accept only after local relaxation,
            // not based on the energy of the unrelaxed kicked shape.
            for (double factor : cfg.kickFactors) {
                if (improved) break;
                for (size_t j=0;j<spec.lowModes.size() && !improved;++j) {
                    const Array& mode=spec.lowModes[j];
                    const double maxNode=maxNodeNorm(mode);
                    if (!(maxNode>0.0)) continue;
                    for (int sign : {+1,-1}) {
                        ++attempts;
                        const double amp=factor*ell;
                        Array start(n);
                        for (size_t i=0;i<n;++i)
                            start[i]=best[i]+sign*amp*mode[i]/maxNode;
                        gsl_vector_view sv=gsl_vector_view_array(start.data(),n);
                        const double kickE=lattice.getEnergy(&sv.vector);
                        std::cout << "\nTrial " << attempts << ": mode " << j+1
                                  << ", sign " << sign << ", max kick " << amp
                                  << ", kicked energy " << kickE << std::endl;
                        if (!std::isfinite(kickE)) {
                            std::cout << "  REJECTED: non-finite kick" << std::endl;
                            lattice.setPositionVector(&bv.vector);
                            continue;
                        }
                        Trial t=relax(lattice,func,std::move(start),gradientTolerance,cfg);
                        std::cout << "  Relaxed E = " << t.energy
                                  << ", |grad| = " << t.gradientNorm
                                  << ", iterations = " << t.iterations
                                  << ", GSL status = " << t.status << std::endl;
                        const double threshold=cfg.relativeEnergyImprovement*
                            std::fmax(std::fabs(bestE),1.e-15);
                        // Require a reasonably relaxed candidate, but report the
                        // actual gradient instead of claiming exact convergence.
                        if (std::isfinite(t.energy) && std::isfinite(t.gradientNorm) &&
                            t.energy < bestE-threshold &&
                            t.gradientNorm <= 20.0*gradientTolerance) {
                            best=std::move(t.x);
                            bestE=t.energy;
                            ++accepted;
                            improved=true;
                            std::cout << "  ACCEPTED: lower relaxed energy" << std::endl;
                            // bv now points to old storage; do not use it again.
                            break;
                        }
                        std::cout << "  REJECTED: no sufficiently relaxed improvement" << std::endl;
                        lattice.setPositionVector(&bv.vector);
                    }
                }
            }
            if (!improved) {
                std::cout << "No lower relaxed basin found within this round's trial budget."
                          << std::endl;
                break;
            }
            // Recompute the modes at the new incumbent next round.
        }
    } catch (...) {
        // Restore the best accepted shape even if the exploratory search fails.
        for (size_t i=0;i<n;++i) gsl_vector_set(x,i,best[i]);
        lattice.setPositionVector(x);
        throw;
    }
    for (size_t i=0;i<n;++i) gsl_vector_set(x,i,best[i]);
    Array g(n);
    gsl_vector_view gv=gsl_vector_view_array(g.data(),n);
    lattice.getEnergyGradientSparse(x,&gv.vector);
    bestE=lattice.getEnergy(x);
    std::cout << "\nBasin hopping trials = " << attempts
              << ", accepted = " << accepted
              << "\nBest verified energy = " << bestE
              << "\nFinal gradient norm = " << norm(g)
              << "\n========== END BASIN HOPPING ==========\n" << std::endl;
}
} // namespace shell_basin_hopping
#endif

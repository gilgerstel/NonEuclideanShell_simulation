#ifndef SHELL_HESSIAN_DIAGNOSTIC_H
#define SHELL_HESSIAN_DIAGNOSTIC_H

#include "NonEuclideanShell.H"
#include <gsl/gsl_eigen.h>
#include <gsl/gsl_errno.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

// Diagnostic only, for an unconstrained, completely free shell.
// No changes to the objective, GSL optimizer, or final positions.
namespace shell_hessian_diagnostic {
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
    vals.resize(physical);
    return Spectrum{vals,softest,asymmetry,shift};
}

inline void run(NonEuclideanShell& lattice,const gsl_vector* x) {
    // Only call for the present all-free shell test. This checks the
    // vector layout, not the fixed/slave flags (those are private).
    if (x->size < 9 || x->size%3 != 0)
        throw std::runtime_error("Hessian diagnostic needs all-free xyz DOFs");
    std::cout << std::setprecision(15);
    const std::vector<Array> basis=rigidBasis(x);
    if (basis.size()!=6)
        throw std::runtime_error("Expected six independent rigid motions");
    const size_t n=x->size;
    Array g(n), work(n);
    for (size_t i=0;i<n;++i) work[i]=gsl_vector_get(x,i);
    gsl_vector_view gv=gsl_vector_view_array(g.data(),n);
    gsl_vector_view w=gsl_vector_view_array(work.data(),n);
    const double e0=lattice.getEnergy(x);
    lattice.getEnergyGradientSparse(x,&gv.vector);
    std::cout << "\n========== HESSIAN STABILITY DIAGNOSTIC ==========\n"
              << "Base energy = " << e0 << '\n'
              << "Base gradient norm = " << norm(g) << '\n'
              << "Rigid modes removed = " << basis.size() << std::endl;
    Spectrum coarse=spectrum(lattice,x,1.e-4,basis);
    Spectrum fine=spectrum(lattice,x,5.e-5,basis);
    std::cout << "\nStep-size comparison:\n"
              << "  lambda_min (1e-4) = " << coarse.eigenvalues[0] << '\n'
              << "  lambda_min (5e-5) = " << fine.eigenvalues[0] << '\n'
              << "  |soft mode overlap| = " << std::fabs(dot(coarse.softest,fine.softest)) << '\n';

    // Verify the softest mode using the actual, unmodified energy.
    // s is the Euclidean norm of the entire nodal displacement;
    // choose it via the maximum displacement of any one node.
    const Array& v=fine.softest;
    double maxNode=0.0;
    for (size_t i=0;i<n;i+=3) {
        double len=std::sqrt(v[i]*v[i]+v[i+1]*v[i+1]+v[i+2]*v[i+2]);
        if (len>maxNode) maxNode=len;
    }
    if (!(maxNode>0.0)) throw std::runtime_error("Zero soft mode");
    std::cout << "\nDirect energy test along the softest mode:\n"
              << "  directional gradient = " << dot(g,v) << '\n'
              << "  max_node_displacement   E_plus-E0   E_minus-E0   centered_curvature\n";
    const double amplitudes[]={1.e-4,5.e-4,1.e-3,5.e-3,1.e-2};
    for (double amp : amplitudes) {
        const double s=amp/maxNode;
        for (size_t i=0;i<n;++i) work[i]=gsl_vector_get(x,i)+s*v[i];
        double ep=lattice.getEnergy(&w.vector);
        for (size_t i=0;i<n;++i) work[i]=gsl_vector_get(x,i)-s*v[i];
        double em=lattice.getEnergy(&w.vector);
        std::cout << "  " << amp << "   " << ep-e0 << "   " << em-e0
                  << "   " << ((ep-e0)+(em-e0))/(s*s) << '\n';
    }
    lattice.setPositionVector(x);
    std::cout << "Restored base energy = " << lattice.getEnergy(x) << '\n'
              << "========== END HESSIAN DIAGNOSTIC ==========\n" << std::endl;
}
} // namespace shell_hessian_diagnostic
#endif

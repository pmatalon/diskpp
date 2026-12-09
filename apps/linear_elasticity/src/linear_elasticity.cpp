/*
 *       /\        Matteo Cicuttin (C) 2016, 2017
 *      /__\       matteo.cicuttin@enpc.fr
 *     /_\/_\      École Nationale des Ponts et Chaussées - CERMICS
 *    /\    /\
 *   /__\  /__\    DISK++, a template library for DIscontinuous SKeletal
 *  /_\/_\/_\/_\   methods.
 *
 * This file is copyright of the following authors:
 * Matteo Cicuttin (C) 2016, 2017, 2018         matteo.cicuttin@enpc.fr
 * Nicolas Pignet  (C) 2018                     nicolas.pignet@enpc.fr
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * If you use this code or parts of it for scientific publications, you
 * are required to cite it as following:
 *
 * Implementation of Discontinuous Skeletal methods on arbitrary-dimensional,
 * polytopal meshes using generic programming.
 * M. Cicuttin, D. A. Di Pietro, A. Ern.
 * Journal of Computational and Applied Mathematics.
 * DOI: 10.1016/j.cam.2017.09.017
 */

#include <iomanip>
#include <iostream>
#include <regex>
#include <set>
#include <sstream>
#include <unistd.h>

#include "diskpp/boundary_conditions/boundary_conditions.hpp"
#include "diskpp/geometry/geometry.hpp"
#include "diskpp/loaders/loader.hpp"

#include "diskpp/common/timecounter.hpp"

#define _USE_MATH_DEFINES
#include <cmath>

#include "linear_elasticity_solver.hpp"

struct run_params
{
    size_t degree;
    int    l;
    bool   verbose;
    bool   use_fhhos4; // -s fhhos4, or -s lu
    bool   rigid_modes; /* -r: fhhos4 with the rotations in its near null space */
    bool   beam;   /* -b: clamped on the boundary 2, free elsewhere, under its own weight (no exact solution: the
                      "L2 error" is then the norm of the solution) */
    bool   traction; /* -t: pure traction, the traction of the manufactured solution on the whole boundary of the unit
                        square or cube (no Dirichlet face: the solution up to a rigid motion, fhhos4 with the rotations) */
};

/* -t: the outward normal of the unit square or cube at a point of its boundary, not on an edge (a quadrature point) */
template<typename T, size_t N>
disk::static_vector<T, N>
unit_box_normal(const disk::point<T, N>& p)
{
    disk::static_vector<T, N> n = disk::static_vector<T, N>::Zero();
    for (size_t i = 0; i < N; i++)
    {
        if (std::abs(p[i]) < 1e-10)
            n(i) = -1;
        else if (std::abs(p[i] - 1) < 1e-10)
            n(i) = 1;
    }
    if (n.cwiseAbs().sum() != 1)
        throw std::invalid_argument("-t: a boundary point not on one side of the unit square or cube");
    return n;
}

/* -t: the traction sigma(u) n of the manufactured solution (that of the Dirichlet case: in 3D, the 2D one in the plane
 * (x, y), u_z = 0), sigma = 2 mu eps(u) + lambda div(u) I */
template<typename T, size_t N>
disk::static_vector<T, N>
manufactured_traction(const disk::point<T, N>& p, const ElasticityParameters& material_data)
{
    const T x = p.x(), y = p.y(), c = 1.0 / (1 + material_data.lambda);
    Eigen::Matrix<T, 3, 3> G = Eigen::Matrix<T, 3, 3>::Zero(); /* G(i, j) = d u_i / d x_j */
    G(0, 0) = -2 * M_PI * sin(2 * M_PI * y) * sin(2 * M_PI * x) + c * M_PI * cos(M_PI * x) * sin(M_PI * y);
    G(0, 1) = 2 * M_PI * cos(2 * M_PI * y) * (cos(2 * M_PI * x) - 1) + c * M_PI * sin(M_PI * x) * cos(M_PI * y);
    G(1, 0) = -2 * M_PI * cos(2 * M_PI * x) * (cos(2 * M_PI * y) - 1) + c * M_PI * cos(M_PI * x) * sin(M_PI * y);
    G(1, 1) = 2 * M_PI * sin(2 * M_PI * x) * sin(2 * M_PI * y) + c * M_PI * sin(M_PI * x) * cos(M_PI * y);
    const Eigen::Matrix<T, 3, 3> sigma = material_data.mu * (G + G.transpose()) + material_data.lambda * G.trace() * Eigen::Matrix<T, 3, 3>::Identity();
    return sigma.template topLeftCorner<N, N>() * unit_box_normal(p);
}

/* -t: the traction g on the whole boundary (Neumann on every boundary id of the mesh) */
template<typename Mesh, typename Bnd, typename Function>
void
add_neumann_everywhere(const Mesh& msh, Bnd& bnd, const Function& g)
{
    std::set<size_t> ids;
    for (auto itor = msh.boundary_faces_begin(); itor != msh.boundary_faces_end(); itor++)
        ids.insert(msh.boundary_id(msh.lookup(*itor)));
    for (size_t id : ids)
        bnd.addNeumannBC(disk::NEUMANN, id, g);
}

template<template<typename, size_t, typename> class Mesh, typename T, typename Storage>
void
run_linear_elasticity_solver(const Mesh<T, 2, Storage>& msh,
                             const run_params&          rp,
                             const ElasticityParameters material_data)
{
    typedef Mesh<T, 2, Storage>                            mesh_type;
    typedef disk::static_vector<T, 2>                      result_type;
    typedef disk::vector_boundary_conditions<mesh_type>    Bnd_type;

    timecounter tc;
    tc.tic();

    auto load = [material_data](const disk::point<T, 2>& p) -> result_type {
        const T lambda = material_data.lambda;
        const T mu     = material_data.mu;

        T fx =
          lambda * cos(M_PI * (p.x() + p.y())) -
          2.0 * mu *
            ((4 * lambda + 4) * sin(2 * M_PI * p.y()) * cos(2 * M_PI * p.x()) + sin(M_PI * p.x()) * sin(M_PI * p.y())) +
          2.0 * mu *
            (2.0 * lambda * sin(2 * M_PI * p.y()) + 2.0 * sin(2 * M_PI * p.y()) + 0.5 * cos(M_PI * (p.x() + p.y())));
        T fy =
          lambda * cos(M_PI * (p.x() + p.y())) +
          2.0 * mu *
            ((4 * lambda + 4) * sin(2 * M_PI * p.x()) * cos(2 * M_PI * p.y()) - sin(M_PI * p.x()) * sin(M_PI * p.y())) -
          2.0 * mu *
            (2.0 * lambda * sin(2 * M_PI * p.x()) + 2.0 * sin(2 * M_PI * p.x()) - 0.5 * cos(M_PI * (p.x() + p.y())));

        return -M_PI * M_PI / (lambda + 1) * result_type{fx, fy};
    };

    auto solution = [material_data](const disk::point<T, 2>& p) -> result_type {
        T fx = sin(2 * M_PI * p.y()) * (cos(2 * M_PI * p.x()) - 1) +
               1.0 / (1 + material_data.lambda) * sin(M_PI * p.x()) * sin(M_PI * p.y());
        T fy = -sin(2 * M_PI * p.x()) * (cos(2 * M_PI * p.y()) - 1) +
               1.0 / (1 + material_data.lambda) * sin(M_PI * p.x()) * sin(M_PI * p.y());

        return result_type{fx, fy};
    };

    auto load_tc = [&](const auto& p) -> result_type {
        if (!rp.beam)
            return load(p);
        result_type f     = result_type::Zero();
        f(f.size() - 1) = -1;
        return f;
    };
    auto solution_tc = [&](const auto& p) -> result_type {
        if (!rp.beam)
            return solution(p);
        return result_type::Zero();
    };

    Bnd_type bnd(msh);
    if (rp.beam)
        bnd.addDirichletBC(disk::CLAMPED, 2, solution_tc);
    else if (rp.traction)
        add_neumann_everywhere(msh, bnd, [&](const auto& p) -> result_type { return manufactured_traction(p, material_data); });
    else
        bnd.addDirichletEverywhere(solution_tc);

    linear_elasticity_solver<mesh_type> le(msh, bnd, material_data, rp.degree, rp.l);
    le.verbose(rp.verbose);
    le.use_fhhos4(rp.use_fhhos4);
    le.use_rigid_modes(rp.rigid_modes);

    le.changeElasticityParameters(material_data);

    assembly_info assembling_info = le.assemble(load_tc);

    solver_info solve_info = le.solve();

    postprocess_info post_info = le.postprocess(load_tc);

    tc.toc();

    if (le.verbose())
    {
        std::cout << std::endl;
        std::cout << "************************************************************" << std::endl;
        std::cout << "** Time to solve the problem " << tc.elapsed() << " sec" << std::endl;
        std::cout << "**** Assembly time: " << assembling_info.time_assembly << " sec" << std::endl;
        std::cout << "****** Gradient reconstruction: " << assembling_info.time_gradrec << " sec" << std::endl;
        std::cout << "****** Divergence reconstruction: " << assembling_info.time_divrec << " sec" << std::endl;
        std::cout << "****** Stabilisation: " << assembling_info.time_stab << " sec" << std::endl;
        std::cout << "****** Static condensation: " << assembling_info.time_statcond << " sec" << std::endl;
        std::cout << "**** Solver time: " << solve_info.time_solver << " sec" << std::endl;
        std::cout << "**** Postprocess time: " << post_info.time_postprocess << " sec" << std::endl;
        std::cout << "***********************************************************" << std::endl;
    }

    std::cout << "Discetisation h: " << disk::average_diameter(msh) << std::endl;
    std::cout << "L2 error: " << le.compute_l2_displacement_error(solution_tc) << std::endl;

    le.compute_continuous_displacement("depl2d.msh");
    //  le.compute_discontinuous_stress("stress2d.msh");
}

template<template<typename, size_t, typename> class Mesh, typename T, typename Storage>
void
run_linear_elasticity_solver(const Mesh<T, 3, Storage>& msh, run_params& rp, ElasticityParameters material_data)
{
    typedef Mesh<T, 3, Storage>                            mesh_type;
    typedef disk::static_vector<T, 3>                      result_type;
    typedef disk::vector_boundary_conditions<mesh_type>    Bnd_type;

    timecounter tc;
    tc.tic();

    auto load = [material_data](const disk::point<T, 3>& p) -> result_type {
        const T lambda = material_data.lambda;
        const T mu     = material_data.mu;

        T fx =
          lambda * cos(M_PI * (p.x() + p.y())) -
          2.0 * mu *
            ((4 * lambda + 4) * sin(2 * M_PI * p.y()) * cos(2 * M_PI * p.x()) + sin(M_PI * p.x()) * sin(M_PI * p.y())) +
          2.0 * mu *
            (2.0 * lambda * sin(2 * M_PI * p.y()) + 2.0 * sin(2 * M_PI * p.y()) + 0.5 * cos(M_PI * (p.x() + p.y())));
        T fy =
          lambda * cos(M_PI * (p.x() + p.y())) +
          2.0 * mu *
            ((4 * lambda + 4) * sin(2 * M_PI * p.x()) * cos(2 * M_PI * p.y()) - sin(M_PI * p.x()) * sin(M_PI * p.y())) -
          2.0 * mu *
            (2.0 * lambda * sin(2 * M_PI * p.x()) + 2.0 * sin(2 * M_PI * p.x()) - 0.5 * cos(M_PI * (p.x() + p.y())));

        return -M_PI * M_PI / (lambda + 1) * result_type{fx, fy, 0};
    };

    auto solution = [material_data](const disk::point<T, 3>& p) -> result_type {
        T fx = sin(2 * M_PI * p.y()) * (cos(2 * M_PI * p.x()) - 1) +
               1.0 / (1 + material_data.lambda) * sin(M_PI * p.x()) * sin(M_PI * p.y());
        T fy = -sin(2 * M_PI * p.x()) * (cos(2 * M_PI * p.y()) - 1) +
               1.0 / (1 + material_data.lambda) * sin(M_PI * p.x()) * sin(M_PI * p.y());

        return result_type{fx, fy, 0};
    };

    auto load_tc = [&](const auto& p) -> result_type {
        if (!rp.beam)
            return load(p);
        result_type f     = result_type::Zero();
        f(f.size() - 1) = -1;
        return f;
    };
    auto solution_tc = [&](const auto& p) -> result_type {
        if (!rp.beam)
            return solution(p);
        return result_type::Zero();
    };

    Bnd_type bnd(msh);
    if (rp.beam)
        bnd.addDirichletBC(disk::CLAMPED, 2, solution_tc);
    else if (rp.traction)
        add_neumann_everywhere(msh, bnd, [&](const auto& p) -> result_type { return manufactured_traction(p, material_data); });
    else
        bnd.addDirichletEverywhere(solution_tc);

    linear_elasticity_solver<mesh_type> le(msh, bnd, material_data, rp.degree, rp.l);
    le.verbose(rp.verbose);
    le.use_fhhos4(rp.use_fhhos4);
    le.use_rigid_modes(rp.rigid_modes);

    le.changeElasticityParameters(material_data);

    assembly_info assembling_info = le.assemble(load_tc);

    solver_info solve_info = le.solve();

    postprocess_info post_info = le.postprocess(load_tc);

    tc.toc();

    if (le.verbose())
    {
        std::cout << std::endl;
        std::cout << "***********************************************************" << std::endl;
        std::cout << "** Time to solve the problem " << tc.elapsed() << " sec" << std::endl;
        std::cout << "**** Assembly time: " << assembling_info.time_assembly << " sec" << std::endl;
        std::cout << "****** Gradient reconstruction: " << assembling_info.time_gradrec << " sec" << std::endl;
        std::cout << "****** Divergence reconstruction: " << assembling_info.time_divrec << " sec" << std::endl;
        std::cout << "****** Stabilisation: " << assembling_info.time_stab << " sec" << std::endl;
        std::cout << "****** Static condensation: " << assembling_info.time_statcond << " sec" << std::endl;
        std::cout << "**** Solver time: " << solve_info.time_solver << " sec" << std::endl;
        std::cout << "**** Postprocess time: " << post_info.time_postprocess << " sec" << std::endl;
        std::cout << "***********************************************************" << std::endl;
    }

    std::cout << "Discetisation h: " << disk::average_diameter(msh) << std::endl;
    std::cout << "L2 error: " << le.compute_l2_displacement_error(solution_tc) << std::endl;

    le.compute_continuous_displacement("depl3d.msh");
    //  le.compute_discontinuous_stress("stress3d.msh");
}

int
main(int argc, char** argv)
{
    using RealType = double;

    char* mesh_filename = nullptr;
    int   degree        = 1;
    int   l             = 0;

    run_params rp;
    rp.degree  = 1;
    rp.l       = 0;
    rp.verbose = true;
    rp.use_fhhos4 = false;
    rp.beam    = false;
    rp.traction = false;
    rp.rigid_modes = false;

    // Elasticity Parameters
    ElasticityParameters material_data;

    material_data.mu     = 1;
    material_data.lambda = 1;

    int ch;

    while ((ch = getopt(argc, argv, "k:l:v:s:bL:rt")) != -1)
    {
        switch (ch)
        {
            case 'k':
                degree = atoi(optarg);
                if (degree < 0)
                {
                    std::cout << "Degree must be positive. Falling back to 1." << std::endl;
                    degree = 1;
                }
                rp.degree = degree;
                break;

            case 'l':
                rp.l = atoi(optarg);
                if (rp.l < -1 or rp.l > 1)
                {
                    std::cout << "l can be -1, 0 or 1. Falling back to 0." << std::endl;
                    rp.l = 0;
                }
                break;

            case 'v': rp.verbose = true; break;

            case 's':
                if (std::string(optarg) != "lu" and std::string(optarg) != "fhhos4")
                {
                    std::cout << "-s: lu or fhhos4" << std::endl;
                    exit(1);
                }
                rp.use_fhhos4 = std::string(optarg) == "fhhos4";
                break;

            case 'b': rp.beam = true; break;

            case 'r': rp.rigid_modes = true; break;

            case 't': rp.traction = true; rp.rigid_modes = true; break;

            case 'L': material_data.lambda = atof(optarg); break;

            case '?':
            default: std::cout << "wrong arguments" << std::endl; exit(1);
        }
    }

    argc -= optind;
    argv += optind;

    if (rp.traction && (!rp.use_fhhos4 || rp.beam))
    {
        std::cout << "-t: with -s fhhos4 (the direct solver does not solve the singular system), without -b" << std::endl;
        exit(1);
    }

    mesh_filename = argv[0];

    /* FVCA5 2D */
    if (std::regex_match(mesh_filename, std::regex(".*\\.typ1$")))
    {
        std::cout << "Guessed mesh format: FVCA5 2D" << std::endl;
        disk::generic_mesh<RealType,2> msh;
        disk::load_mesh_fvca5_2d<RealType>(mesh_filename, msh);
        run_linear_elasticity_solver(msh, rp, material_data);
        return 0;
    }

    /* Medit 2d*/
    if (std::regex_match(mesh_filename, std::regex(".*\\.medit2d$")))
    {
        std::cout << "Guessed mesh format: Medit format" << std::endl;
        disk::generic_mesh<RealType, 2> msh;
        disk::load_mesh_medit<RealType>(mesh_filename, msh);
        run_linear_elasticity_solver(msh, rp, material_data);
        return 0;
    }

    /* Netgen 2D */
    if (std::regex_match(mesh_filename, std::regex(".*\\.mesh2d$")))
    {
        std::cout << "Guessed mesh format: Netgen 2D" << std::endl;
        disk::simplicial_mesh<RealType, 2> msh;
        disk::load_mesh_netgen<RealType>(mesh_filename, msh);
        run_linear_elasticity_solver(msh, rp, material_data);
        return 0;
    }

    /* DiSk++ cartesian 2D */
    if (std::regex_match(mesh_filename, std::regex(".*\\.quad$")))
    {
        std::cout << "Guessed mesh format: DiSk++ Cartesian 2D" << std::endl;
        disk::cartesian_mesh<RealType, 2> msh;
        disk::load_mesh_diskpp_cartesian<RealType>(mesh_filename, msh);
        run_linear_elasticity_solver(msh, rp, material_data);
        return 0;
    }

    /* Netgen 3D */
    if (std::regex_match(mesh_filename, std::regex(".*\\.mesh$")))
    {
        std::cout << "Guessed mesh format: Netgen 3D" << std::endl;
        disk::simplicial_mesh<RealType, 3> msh;
        disk::load_mesh_netgen<RealType>(mesh_filename, msh);
        run_linear_elasticity_solver(msh, rp, material_data);
        return 0;
    }

    /* FVCA6 3D */
    if (std::regex_match(mesh_filename, std::regex(".*\\.msh$")))
    {
        std::cout << "Guessed mesh format: FVCA6 3D" << std::endl;
        disk::generic_mesh<RealType,3> msh;
        disk::load_mesh_fvca6_3d<RealType>(mesh_filename, msh);
        run_linear_elasticity_solver(msh, rp, material_data);
        return 0;
    }

    /* DiSk++ cartesian 3D */
    if (std::regex_match(mesh_filename, std::regex(".*\\.hex$")))
    {
        std::cout << "Guessed mesh format: DiSk++ Cartesian 3D" << std::endl;
        disk::cartesian_mesh<RealType, 3> msh;
        disk::load_mesh_diskpp_cartesian<RealType>(mesh_filename, msh);
        run_linear_elasticity_solver(msh, rp, material_data);
        return 0;
    }

    std::cout << "Unkwnon mesh format" << std::endl;
    return 0;
}

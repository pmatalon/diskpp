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

/* Solve the linear elasticity problem with HHO method
 * A hybrid high-order locking-free method for linear elasticity on general meshes
 * Di Pietro, Daniele A. and Ern, Alexandre.
 * Comput. Methods Appl. Mech. Engrg. (2015)
 *  DOI: 10.1016/j.cma.2014.09.009
 */

#include <iostream>
#include <sstream>

#include "diskpp/methods/hho"
#include "diskpp/solvers/direct_solvers.hpp"
#ifdef HAVE_FHHOS4
#include <fhhos4>
#endif
#include "diskpp/output/gmshConvertMesh.hpp"
#include "diskpp/output/gmshDisk.hpp"
#include "diskpp/output/postMesh.hpp"
#include "diskpp/common/timecounter.hpp"

#define _USE_MATH_DEFINES
#include <cmath>

struct assembly_info
{
    size_t linear_system_size;
    double time_gradrec, time_statcond, time_stab, time_assembly, time_divrec;
};

struct solver_info
{
    double time_solver;
};

struct postprocess_info
{
    double time_postprocess;
};

struct ElasticityParameters
{
    double lambda;
    double mu;
};

template<typename Mesh>
class linear_elasticity_solver
{
    typedef Mesh                                mesh_type;
    typedef typename mesh_type::coordinate_type scalar_type;
    typedef typename mesh_type::cell            cell_type;
    typedef typename mesh_type::face            face_type;

    typedef disk::vector_boundary_conditions<mesh_type> bnd_type;

    typedef disk::dynamic_matrix<scalar_type> matrix_dynamic;
    typedef disk::dynamic_vector<scalar_type> vector_dynamic;

    typedef disk::assembler_mechanics<mesh_type> assembler_type;

    size_t m_cell_degree, m_face_degree;

    const static size_t dimension = mesh_type::dimension;

    const bnd_type&                      m_bnd;
    const mesh_type&                     m_msh;
    typename disk::hho_degree_info m_hdi;
    assembler_type                       m_assembler;

    std::vector<vector_dynamic> m_solution_data;
    vector_dynamic              m_system_solution;
    vector_dynamic              m_cell_solution; // fhhos4 solves the cell unknowns as well

    std::vector<vector_dynamic> m_bL;
    std::vector<matrix_dynamic> m_AL;

    bool m_verbose;
    bool m_use_fhhos4 = false;
    bool m_rigid_modes = false; /* fhhos4: the rotations in its near null space, not only the translations */

    /* The rigid body mode i at the point p: the translations, then the rotations about the origin */
    static disk::static_vector<scalar_type, dimension>
    rigid_mode(size_t i, const typename mesh_type::point_type& p)
    {
        disk::static_vector<scalar_type, dimension> v = disk::static_vector<scalar_type, dimension>::Zero();
        if (i < dimension)
        {
            v(i) = 1;
            return v;
        }
        size_t r = dimension;
        for (size_t a = 0; a < dimension; a++)
            for (size_t b = a + 1; b < dimension; b++, r++)
                if (r == i)
                {
                    v(a) = -p[b];
                    v(b) = p[a];
                }
        return v;
    }

    ElasticityParameters m_elas_parameters;

  public:
    linear_elasticity_solver(const mesh_type&           msh,
                             const bnd_type&            bnd,
                             const ElasticityParameters data,
                             int                        degree,
                             int                        l = 0) :
      m_msh(msh),
      m_verbose(false), m_bnd(bnd)
    {
        if (l < -1 or l > 1)
        {
            std::cout << "'l' should be -1, 0 or 1. Reverting to 0." << std::endl;
            l = 0;
        }

        if (degree == 0 && l == -1)
        {
            std::cout << "'l' should be 0 or 1. Reverting to 0." << std::endl;
            l = 0;
        }

        m_cell_degree = degree + l;
        m_face_degree = degree;

        m_elas_parameters.mu     = data.mu;
        m_elas_parameters.lambda = data.lambda;

        m_hdi       = disk::hho_degree_info(m_cell_degree, m_face_degree);
        m_assembler = disk::make_mechanics_assembler(m_msh, m_hdi, m_bnd);
        m_AL.clear();
        m_AL.reserve(m_msh.cells_size());

        m_bL.clear();
        m_bL.reserve(m_msh.cells_size());

        if (m_verbose)
            m_hdi.info_degree();
    }

    void
    changeElasticityParameters(const ElasticityParameters data)
    {
        m_elas_parameters.mu     = data.mu;
        m_elas_parameters.lambda = data.lambda;
    }

    bool
    verbose(void) const
    {
        return m_verbose;
    }
    void
    verbose(bool v)
    {
        m_verbose = v;
    }

    void
    use_fhhos4(bool f)
    {
        m_use_fhhos4 = f;
    }

    void
    use_rigid_modes(bool f)
    {
        m_rigid_modes = f;
    }

    size_t
    getDofs()
    {
        return m_msh.faces_size() * disk::vector_basis_size(m_hdi.face_degree(), dimension - 1, dimension);
    }

    template<typename LoadFunction>
    assembly_info
    assemble(const LoadFunction& lf)
    {
        assembly_info ai;
        bzero(&ai, sizeof(ai));

        timecounter tc;

        for (auto& cl : m_msh)
        {
            tc.tic();
            const auto sgr = disk::make_vector_hho_symmetric_laplacian(m_msh, cl, m_hdi);
            const auto sg  = disk::make_matrix_hho_symmetric_gradrec(m_msh, cl, m_hdi);
            tc.toc();
            ai.time_gradrec += tc.elapsed();

            tc.tic();
            const auto dr = make_hho_divergence_reconstruction(m_msh, cl, m_hdi);
            tc.toc();
            ai.time_divrec += tc.elapsed();

            tc.tic();
            matrix_dynamic stab;
            if (m_hdi.cell_degree() == (m_hdi.face_degree() + 1))
            {
                stab = make_vector_hdg_stabilization(m_msh, cl, m_hdi);
            }
            else
            {
                stab = make_vector_hho_stabilization(m_msh, cl, sgr.first, m_hdi);
            }
            tc.toc();
            ai.time_stab += tc.elapsed();

            tc.tic();
            auto                 cb       = disk::make_vector_monomial_basis(m_msh, cl, m_hdi.cell_degree());
            const auto           cell_rhs = make_rhs(m_msh, cl, cb, lf, 1);
            const matrix_dynamic loc =
              2.0 * m_elas_parameters.mu * (sg.second + stab) + m_elas_parameters.lambda * dr.second;
            if (m_use_fhhos4)
            {
                /* No static condensation: fhhos4 condenses the system itself */
                vector_dynamic rhs        = vector_dynamic::Zero(loc.rows());
                rhs.head(cell_rhs.size()) = cell_rhs;
                m_assembler.assemble_uncondensed(m_msh, cl, m_bnd, loc, rhs, 2);
                continue;
            }
            const auto scnp = make_vector_static_condensation_withMatrix(m_msh, cl, m_hdi, loc, cell_rhs);

            m_AL.push_back(std::get<1>(scnp));
            m_bL.push_back(std::get<2>(scnp));
            tc.toc();
            ai.time_statcond += tc.elapsed();

            m_assembler.assemble(m_msh, cl, m_bnd, std::get<0>(scnp), 2);
        }

        m_assembler.impose_neumann_boundary_conditions(m_msh, m_bnd);
        m_assembler.finalize();

        ai.linear_system_size = m_assembler.LHS.rows();
        ai.time_assembly      = ai.time_gradrec + ai.time_divrec + ai.time_stab + ai.time_statcond;
        return ai;
    }

    solver_info
    solve(void)
    {
        solver_info si;

        size_t systsz = m_assembler.LHS.rows();
        size_t nnz    = m_assembler.LHS.nonZeros();

        if (verbose())
        {
            std::cout << "Starting linear solver..." << std::endl;
            std::cout << " * Solving for " << systsz << " unknowns." << std::endl;
            std::cout << " * Matrix fill: " << 100.0 * double(nnz) / (systsz * systsz) << "%" << std::endl;
        }

        timecounter tc;

        tc.tic();
        m_system_solution = vector_dynamic::Zero(systsz);

        if (m_use_fhhos4)
        {
            /* The system before static condensation (assemble_uncondensed()): fhhos4 solves the cell and face
             * unknowns. The vector bases are the scalar ones times each unit vector, interleaved: VectorComponents */
            const size_t fbs = disk::vector_basis_size(m_hdi.face_degree(), dimension - 1, dimension);
            m_cell_solution   = vector_dynamic::Zero(m_assembler.RHS_T.size());
#ifdef HAVE_FHHOS4
            fhhos4::Solver solver;
            solver.VectorComponents = dimension;
            solver.Dimension        = dimension;
            solver.FaceDegree       = m_hdi.face_degree();
            solver.CellDegree       = m_hdi.cell_degree();
            solver.Tolerance        = 1e-10;
            solver.Verbosity        = 1; /* times, iterations */
            if (getenv("FHHOS4_TEST_VERBOSITY")) solver.Verbosity = atoi(getenv("FHHOS4_TEST_VERBOSITY")); /* PROTOTYPE */
            if (getenv("FHHOS4_TEST_DOUBLE")) solver.MixedPrecision = false; /* PROTOTYPE */
            if (getenv("FHHOS4_TEST_TOLERANCE")) solver.Tolerance = atof(getenv("FHHOS4_TEST_TOLERANCE")); /* PROTOTYPE */
            if (getenv("FHHOS4_TEST_MAXIT")) solver.MaxIterations = atoi(getenv("FHHOS4_TEST_MAXIT")); /* PROTOTYPE */
            if (getenv("FHHOS4_TEST_COARSE")) solver.CoarseMatrixMaxRows = atoi(getenv("FHHOS4_TEST_COARSE")); /* PROTOTYPE */
            if (getenv("FHHOS4_TEST_VCYCLE")) solver.Cycle = fhhos4::Cycle::V; /* PROTOTYPE */
            /* The near null space of the operator, interpolated on the bases of the cells and of the faces in the
             * system (one column per function): the translations, and the rotations (the rigid body modes) */
            const size_t   cbs = disk::vector_basis_size(m_hdi.cell_degree(), dimension, dimension);
            const size_t   nm  = m_rigid_modes ? dimension * (dimension + 1) / 2 : dimension;
            matrix_dynamic cell_modes(m_assembler.RHS_T.size(), nm), face_modes(systsz, nm);
            for (size_t i = 0; i < nm; i++)
            {
                auto   mode   = [i](const typename mesh_type::point_type& p) { return rigid_mode(i, p); };
                size_t offset = 0;
                for (auto& cl : m_msh)
                {
                    cell_modes.col(i).segment(offset, cbs) = disk::project_function(m_msh, cl, m_hdi.cell_degree(), mode, 2);
                    offset += cbs;
                }
                offset = 0;
                for (auto itor = m_msh.faces_begin(); itor != m_msh.faces_end(); itor++)
                {
                    if (m_bnd.is_dirichlet_face(m_msh.lookup(*itor)))
                        continue;
                    face_modes.col(i).segment(offset, fbs) = disk::project_function(m_msh, *itor, m_hdi.face_degree(), mode, 2);
                    offset += fbs;
                }
            }
            /* No Dirichlet face (pure traction): the rigid body modes are the kernel of the matrix */
            solver.SingularMatrix = m_bnd.nb_faces_dirichlet() == 0;
            solver.SetupSym(m_assembler.ATT, m_assembler.ATF, m_assembler.AFF, cell_modes, face_modes);
            solver.Solve(m_assembler.RHS_T, m_assembler.RHS_F, m_cell_solution, m_system_solution);
            if (getenv("FHHOS4_TEST_RESIDUAL")) /* PROTOTYPE: the condensed residual, and its part orthogonal to the modes */
            {
                vector_dynamic bc(systsz), Ax(systsz);
                solver.CondenseRHS(m_assembler.RHS_T, m_assembler.RHS_F, bc);
                solver.ApplyCondensedMatrix(m_system_solution, Ax);
                const matrix_dynamic Q  = face_modes.householderQr().householderQ() * matrix_dynamic::Identity(systsz, nm);
                const vector_dynamic pb = bc - Q * (Q.transpose() * bc);
                const vector_dynamic r  = pb - Ax;
                const vector_dynamic pr = r - Q * (Q.transpose() * r);
                vector_dynamic v = vector_dynamic::Random(systsz).normalized(), Av(systsz);
                double         normA = 0;
                for (int i = 0; i < 100; i++)
                {
                    solver.ApplyCondensedMatrix(v, Av);
                    normA = Av.norm();
                    v     = Av / normA;
                }
                std::cout << "RESIDUAL fhhos4: |Pb - A x| / |Pb| = " << r.norm() / pb.norm()
                          << ", |P(Pb - A x)| / |Pb| = " << pr.norm() / pb.norm()
                          << ", eps |A| |x| / |Pb| = " << 2.2e-16 * normA * m_system_solution.norm() / pb.norm() << std::endl;
                const auto A = solver.CondensedMatrix(); /* the residual in long double: the rounding of A x */
                vector_dynamic rounding(systsz);
                for (Eigen::Index i = 0; i < A.rows(); i++)
                {
                    long double s = pb[i];
                    for (decltype(A)::InnerIterator it(A, i); it; ++it)
                        s -= (long double)it.value() * m_system_solution[it.col()];
                    rounding[i] = (double)(s - (long double)r[i]);
                }
                std::cout << "RESIDUAL |r_double - r_longdouble| / |Pb| = " << rounding.norm() / pb.norm() << std::endl;
                for (size_t j = 0; j < nm; j++)
                {
                    solver.ApplyCondensedMatrix(Q.col(j), Av);
                    std::cout << "RESIDUAL mode " << j << ": |A q| / |A| = " << Av.norm() / normA << ", |q^T A q| / |A| = " << std::abs(Q.col(j).dot(Av)) / normA << std::endl;
                }
            }
#else
            std::cout << "DiSk++ was built without fhhos4 (-Dfhhos4_DIR=...)" << std::endl;
            exit(1);
#endif
        }
        else
        {
            disk::solvers::sparse_lu(m_assembler.LHS, m_assembler.RHS, m_system_solution);
            if (getenv("FHHOS4_TEST_RESIDUAL")) /* PROTOTYPE: the residual of the direct solution, and its floor */
            {
                vector_dynamic v = vector_dynamic::Random(systsz).normalized();
                double         normA = 0;
                for (int i = 0; i < 100; i++)
                {
                    const vector_dynamic Av = m_assembler.LHS * v;
                    normA                   = Av.norm();
                    v                       = Av / normA;
                }
                const double normB = m_assembler.RHS.norm(), normX = m_system_solution.norm();
                const double residual = (m_assembler.RHS - m_assembler.LHS * m_system_solution).norm();
                std::cout << "RESIDUAL direct: |b - A x| / |b| = " << residual / normB << ", |A| = " << normA << ", |x| = " << normX
                          << ", |b| = " << normB << ", eps |A| |x| / |b| = " << 2.2e-16 * normA * normX / normB
                          << ", |b - A x| / (|A| |x|) = " << residual / (normA * normX) << std::endl;
            }
        }

        tc.toc();
        si.time_solver = tc.elapsed();

        return si;
    }

    template<typename LoadFunction>
    postprocess_info
    postprocess(const LoadFunction& lf)
    {
        const auto   fbs = disk::vector_basis_size(m_hdi.face_degree(), dimension - 1, dimension);
        const auto   cbs = disk::vector_basis_size(m_hdi.cell_degree(), dimension, dimension);

        postprocess_info pi;

        m_solution_data.reserve(m_msh.cells_size());

        const auto solF = m_assembler.expand_solution(m_msh, m_bnd, m_system_solution, 2);

        timecounter tc;
        tc.tic();
        size_t cell_i = 0;
        for (auto& cl : m_msh)
        {
            const auto fcs        = faces(m_msh, cl);
            const auto num_faces  = fcs.size();
            const auto total_dofs = cbs + num_faces * fbs;

            vector_dynamic xFs = vector_dynamic::Zero(num_faces * fbs);
            vector_dynamic x   = vector_dynamic::Zero(total_dofs);

            for (size_t face_i = 0; face_i < num_faces; face_i++)
            {
                const auto fc  = fcs[face_i];
                const auto eid = find_element_id(m_msh.faces_begin(), m_msh.faces_end(), fc);
                if (!eid.first)
                    throw std::invalid_argument("This is a bug: face not found");

                const auto face_id             = eid.second;
                xFs.segment(face_i * fbs, fbs) = solF.segment(face_id * fbs, fbs);
            }

            if (m_use_fhhos4)
                x.segment(0, cbs) = m_cell_solution.segment(cell_i * cbs, cbs);
            else
                x.segment(0, cbs) = m_bL.at(cell_i) - m_AL.at(cell_i) * xFs;
            x.segment(cbs, total_dofs - cbs) = xFs;
            m_solution_data.push_back(x);

            cell_i++;
        }
        tc.toc();
        pi.time_postprocess = tc.elapsed();

        return pi;
    }

    /* No Dirichlet face (pure traction): the solution is defined up to a rigid motion, its L2 projection on the rigid
     * body modes removed from the error */
    template<typename AnalyticalSolution>
    scalar_type
    compute_l2_displacement_error(const AnalyticalSolution& as)
    {
        scalar_type err_dof = 0;

        const size_t cbs      = disk::vector_basis_size(m_hdi.cell_degree(), dimension, dimension);
        const int    diff_deg = m_hdi.face_degree() - m_hdi.cell_degree();
        const int    di       = std::max(diff_deg, 1);
        const size_t nm       = m_bnd.nb_faces_dirichlet() == 0 ? dimension * (dimension + 1) / 2 : 0;

        std::vector<vector_dynamic> diffs;
        std::vector<matrix_dynamic> masses, modes;
        matrix_dynamic              gram = matrix_dynamic::Zero(nm, nm);
        vector_dynamic              h    = vector_dynamic::Zero(nm);
        size_t cell_i = 0;

        for (auto& cl : m_msh)
        {
            const auto x = m_solution_data.at(cell_i++);

            const vector_dynamic true_dof = disk::project_function(m_msh, cl, m_hdi.cell_degree(), as, di);

            auto                 cb   = disk::make_vector_monomial_basis(m_msh, cl, m_hdi.cell_degree());
            const matrix_dynamic mass = disk::make_mass_matrix(m_msh, cl, cb);

            const vector_dynamic comp_dof = x.head(cbs);
            const vector_dynamic diff_dof = (true_dof - comp_dof);
            assert(comp_dof.size() == true_dof.size());
            matrix_dynamic R(cbs, nm);
            for (size_t i = 0; i < nm; i++)
                R.col(i) = disk::project_function(m_msh, cl, m_hdi.cell_degree(), [i](const auto& p) { return rigid_mode(i, p); }, 2);
            gram += R.transpose() * mass * R;
            h += R.transpose() * mass * diff_dof;
            diffs.push_back(diff_dof);
            masses.push_back(mass);
            modes.push_back(R);
        }

        const vector_dynamic rigid = nm > 0 ? vector_dynamic(gram.ldlt().solve(h)) : vector_dynamic();
        for (size_t i = 0; i < diffs.size(); i++)
        {
            const vector_dynamic d = nm > 0 ? vector_dynamic(diffs[i] - modes[i] * rigid) : diffs[i];
            err_dof += d.dot(masses[i] * d);
        }

        return sqrt(err_dof);
    }

    template<typename AnalyticalSolution>
    scalar_type
    compute_l2_stress_error(const AnalyticalSolution& stress) const
    {
        const auto face_degree = m_hdi.face_degree();
        const auto cell_degree = m_hdi.cell_degree();
        const auto rec_degree  = m_hdi.reconstruction_degree();

        size_t      cell_i = 0;
        scalar_type error_stress(0.0);

        for (auto& cl : m_msh)
        {
            const auto           x   = m_solution_data.at(cell_i++);
            const auto           sgr = make_vector_hho_symmetric_laplacian(m_msh, cl, m_hdi);
            const vector_dynamic GTu = sgr.first * x;

            const auto           dr   = make_hho_divergence_reconstruction(m_msh, cl, m_hdi);
            const vector_dynamic divu = dr.first * x;

            auto cbas_v = disk::make_vector_monomial_basis(m_msh, cl, rec_degree);
            auto cbas_s = disk::make_scalar_monomial_basis(m_msh, cl, face_degree);

            auto qps = disk::integrate(m_msh, cl, 2 * rec_degree);
            for (auto& qp : qps)
            {
                const auto gphi   = cbas_v.eval_sgradients(qp.point());
                const auto GT_iqn = disk::eval(GTu, gphi, dimension);

                const auto divphi   = cbas_s.eval_functions(qp.point());
                const auto divu_iqn = disk::eval(divu, divphi);

                const auto sigma =
                  2.0 * m_elas_parameters.mu * GT_iqn +
                  m_elas_parameters.lambda * divu_iqn * disk::static_matrix<scalar_type, dimension, dimension>::Identity();

                const auto stress_diff = (stress(qp.point()) - sigma).eval();

                error_stress += qp.weight() * stress_diff.squaredNorm();
            }
        }

        return sqrt(error_stress);
    }

    void
    compute_continuous_displacement(const std::string& filename) const
    {
        const size_t cell_degree = m_hdi.cell_degree();
        const size_t cbs         = disk::vector_basis_size(cell_degree, dimension, dimension);

        // compute mesh for post-processing
        disk::PostMesh<mesh_type> post_mesh = disk::PostMesh<mesh_type>(m_msh);
        gmsh::Gmesh               gmsh      = disk::convertMesh(post_mesh);
        auto                      storage   = post_mesh.mesh().backend_storage();

        const disk::static_vector<scalar_type, dimension> vzero = disk::static_vector<scalar_type, dimension>::Zero();

        const size_t nb_nodes(gmsh.getNumberofNodes());

        // first(number of data at this node), second(cumulated value)
        std::vector<std::pair<size_t, disk::static_vector<scalar_type, dimension>>> value(nb_nodes, std::make_pair(0, vzero));

        size_t cell_i = 0;
        for (auto& cl : m_msh)
        {
            vector_dynamic x          = m_solution_data.at(cell_i).head(cbs);
            const auto     cell_nodes = post_mesh.nodes_cell(cell_i);
            auto           cbas       = disk::make_vector_monomial_basis(m_msh, cl, cell_degree);

            // Loop on the nodes of the cell
            for (auto& point_id : cell_nodes)
            {
                const auto pt = storage->points[point_id];

                const auto phi = cbas.eval_functions(pt);
                assert(phi.rows() == cbs);
                const auto depl = disk::eval(x, phi);

                // Add displacement at node
                value[point_id].first++;
                value[point_id].second += depl;
            }
            cell_i++;
        }

        std::vector<gmsh::Data>    data;    // create data
        std::vector<gmsh::SubData> subdata; // create subdata
        data.reserve(nb_nodes);             // data has a size of nb_node

        // Compute the average value and save it
        for (size_t i_node = 0; i_node < value.size(); i_node++)
        {
            const disk::static_vector<scalar_type, dimension> depl_avr = value[i_node].second / double(value[i_node].first);

            const gmsh::Data tmp_data(i_node + 1, disk::convertToVectorGmsh(depl_avr));
            data.push_back(tmp_data);
        }

        // Create and init a nodedata view
        gmsh::NodeData nodedata(3, 0.0, "depl_node_cont", data, subdata);
        // Save the view
        nodedata.saveNodeData(filename, gmsh);
    }
};

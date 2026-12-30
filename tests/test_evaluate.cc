// -*- LSST-C++ -*-
/*
 * This file is part of gauss2d.
 *
 * Developed for the LSST Data Management System.
 * This product includes software developed by the LSST Project
 * (https://www.lsst.org).
 * See the COPYRIGHT file at the top-level directory of this distribution
 * for details of code ownership.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include "doctest.h"

#include <experimental/iterator>
#include <memory>
#include <sstream>

#include "lsst/gauss2d/centroid.h"
#include "lsst/gauss2d/ellipse.h"
#include "lsst/gauss2d/evaluate.h"
#include "lsst/gauss2d/vectorimage.h"

namespace g2d = lsst::gauss2d;

typedef g2d::VectorImage<double> Image;
typedef g2d::ImageArray<double, Image> ImageArray;
typedef g2d::VectorImage<size_t> Indices;
typedef g2d::GaussianEvaluator<double, Image, Indices> Evaluator;

typedef std::shared_ptr<double> Value;

TEST_CASE("Evaluator") {
    const size_t n_rows = 5, n_cols = 4, n_comp = 2;
    auto image = std::make_shared<Image>(n_rows, n_cols);

    g2d::ConvolvedGaussians::Data data{};

    std::vector<Value> values;
    values.reserve(n_comp * g2d::N_PARAMS_GAUSS2D);

    for (size_t i = 0; i < n_comp; ++i) {
        auto x = std::make_shared<double>(n_cols / 2);
        auto y = std::make_shared<double>(n_rows / 2);
        values.push_back(x);
        values.push_back(y);

        auto integral = std::make_shared<double>(i);
        values.push_back(integral);

        auto sigma_x = std::make_shared<double>(n_cols / (i + 2));
        auto sigma_y = std::make_shared<double>(n_rows / (i + 2));
        auto rho = std::make_shared<double>(0);
        values.push_back(sigma_x);
        values.push_back(sigma_y);
        values.push_back(rho);

        data.emplace_back(std::make_shared<g2d::ConvolvedGaussian>(
                std::make_shared<const g2d::Gaussian>(
                        std::make_shared<g2d::Centroid>(
                                std::make_shared<g2d::CentroidValues>(std::move(x), std::move(y))),
                        std::make_shared<g2d::Ellipse>(std::make_shared<g2d::EllipseValues>(
                                std::move(sigma_x), std::move(sigma_y), std::move(rho))),
                        std::make_shared<g2d::GaussianIntegralValue>(std::move(integral))),
                std::make_shared<const g2d::Gaussian>(std::make_shared<g2d::Centroid>(0, 0),
                                                      std::make_shared<g2d::Ellipse>(0, 0, 0),
                                                      std::make_shared<g2d::GaussianIntegralValue>())));
    }
    const size_t n_params = values.size();
    CHECK_EQ(n_params, n_comp * g2d::N_PARAMS_GAUSS2D);

    auto gaussians = std::make_shared<const g2d::ConvolvedGaussians>(data);
    auto sigma_inv = std::make_shared<Image>(n_rows, n_cols);
    const double err = 1e-5;
    sigma_inv->fill(1 / err);

    auto eval_img = std::make_shared<Evaluator>(gaussians, nullptr, nullptr, image);

    CHECK_NE(image, nullptr);
    CHECK_EQ(eval_img->get_n_cols(), n_cols);
    CHECK_EQ(eval_img->get_n_rows(), n_rows);
    CHECK_EQ(eval_img->get_size(), n_cols * n_rows);

    double loglike_img = eval_img->loglike_pixel();
    CHECK_EQ(loglike_img, 0);

    double x_min = 2.0;
    double y_min = 1.0;
    auto coordsys2 = std::make_shared<g2d::CoordinateSystem>(1., 1., x_min, y_min);
    auto image2 = std::make_shared<Image>(n_rows, n_cols, Image::_value_default_ptr(), coordsys2);
    CHECK_EQ(*coordsys2, image2->get_coordsys());
    auto eval_offset = std::make_shared<Evaluator>(gaussians, nullptr, nullptr, image2);
    CHECK_EQ(eval_offset->get_coordsys(), *coordsys2);

    eval_offset->loglike_pixel();
    CHECK_EQ(image2->get_value(0, 0), image->get_value(y_min, x_min));

    // Add a small offset so the chi is not zero everywhere
    *image += err;

    auto eval_like = std::make_shared<Evaluator>(gaussians, image, sigma_inv);

    CHECK_NE(sigma_inv, nullptr);

    double loglike_like = eval_like->loglike_pixel();
    CHECK_NE(loglike_like, 0);

    auto img_loglike_grads = std::make_shared<Image>(1, n_params);
    ImageArray::Data data_loglike_grads = {img_loglike_grads};

    Evaluator eval_loglike_grad(gaussians, image, sigma_inv, nullptr,
                                nullptr,  // residual,
                                std::make_shared<ImageArray>(&data_loglike_grads));
    eval_loglike_grad.loglike_pixel();

    double dx = 1e-8;

    for (size_t idx_param = 0; idx_param < n_params; idx_param++) {
        double& value = *(values[idx_param]);
        double value_old = value;
        value += dx;
        double dloglike_findif = eval_like->loglike_pixel();
        value = value_old - dx;
        dloglike_findif = (dloglike_findif - eval_like->loglike_pixel()) / (2 * dx);
        double dloglike_eval = img_loglike_grads->get_value(0, idx_param);
        double delta_dloglike_max = 1e-3 * std::abs((dloglike_eval + dloglike_findif) / 2.) + 1e-4;
        CHECK_LT(std::abs(dloglike_eval - dloglike_findif), delta_dloglike_max);
        value = value_old;
    }

    ImageArray::Data data_jacs;
    for (size_t idx_param = 0; idx_param < n_params; idx_param++) {
        data_jacs.push_back(std::make_shared<Image>(n_rows, n_cols));
    }

    auto jacs = std::make_shared<ImageArray>(&data_jacs);

    Evaluator eval_jacob(gaussians, image, sigma_inv, nullptr,
                         nullptr,  // residual,
                         jacs
                         /*      map_grad_in,
                                 factors_grad_in,
                                 map_extra_in,
                                 factors_extra_in
                                 //, background
                         */
    );

    CHECK_NE(gaussians, nullptr);

    double loglike_jacob = eval_jacob.loglike_pixel();
    CHECK_EQ(loglike_jacob, loglike_like);

    // Subtract that small offset back from the image
    *image += -err;

    auto image_param = std::make_shared<Image>(n_rows, n_cols);
    auto eval_img_new = std::make_shared<Evaluator>(gaussians, nullptr, nullptr, image_param);

    const double eps = 1e-6;
    const double atol = 1e-4;
    const double rtol = 1e-4;

    std::vector<std::string> errors;

    for (size_t idx_param = 0; idx_param < 10; idx_param++) {
        const auto& jacs_param = jacs->at(idx_param);
        const auto& param = values[idx_param];
        *param += eps;

        eval_img_new->loglike_pixel();

        size_t n_failed = 0;
        for (unsigned int i = 0; i < n_cols; ++i) {
            for (unsigned int j = 0; j < n_rows; ++j) {
                double delta = sigma_inv->get_value(j, i) / eps
                               * (image_param->get_value(j, i) - image->get_value(j, i));
                double jac = jacs_param.get_value(j, i);
                if (jac != delta) {
                    double diff_grad = delta - jac;
                    double diff_grad_abs = std::abs(diff_grad);
                    // Same as numpy.is_close
                    const double margin = atol + rtol * std::abs(jac);
                    n_failed += !(diff_grad_abs <= margin);
                }
            }
        }

        if ((n_failed > 0)) {
            errors.push_back("Param[" + std::to_string(idx_param) + "] n_failed=" + std::to_string(n_failed));
        }

        *param -= eps;
    }

    std::string errormsg = "";
    if (!errors.empty()) {
        std::stringstream ss;
        ss << "";
        std::copy(std::begin(errors), std::end(errors), std::experimental::make_ostream_joiner(ss, "\n"));
        errormsg = ss.str();
    }
    CHECK_EQ(errormsg, "");
}

std::shared_ptr<const g2d::ConvolvedGaussians> make_gaussians(double integral) {
    return std::make_shared<const g2d::ConvolvedGaussians>(
            g2d::ConvolvedGaussians::Data{std::make_shared<g2d::ConvolvedGaussian>(
                    std::make_shared<const g2d::Gaussian>(
                            std::make_shared<g2d::Centroid>(2.2, 2.6),
                            std::make_shared<g2d::Ellipse>(1.5, 1.2, 0.2),
                            std::make_shared<g2d::GaussianIntegralValue>(integral)),
                    std::make_shared<const g2d::Gaussian>(std::make_shared<g2d::Centroid>(0, 0),
                                                          std::make_shared<g2d::Ellipse>(1, 1, 0)))});
}

TEST_CASE("Evaluator background") {
    const size_t n_rows = 5, n_cols = 4;
    const double level = 3.0;
    auto gaussians = make_gaussians(2.0);
    auto background = std::make_shared<Image>(1, 1);
    background->fill(level);

    auto image = std::make_shared<Image>(n_rows, n_cols);
    Evaluator(gaussians, nullptr, nullptr, image).loglike_pixel();
    auto image_background = std::make_shared<Image>(n_rows, n_cols);
    Evaluator(gaussians, nullptr, nullptr, image_background, nullptr, nullptr, nullptr, nullptr, nullptr,
              nullptr, background)
            .loglike_pixel();
    for (size_t row = 0; row < n_rows; ++row) {
        for (size_t col = 0; col < n_cols; ++col) {
            CHECK_EQ(image_background->get_value(row, col),
                     doctest::Approx(image->get_value(row, col) + level));
        }
    }

    // The residuals of the image without a background are all equal to its level
    auto sigma_inv = std::make_shared<Image>(n_rows, n_cols);
    sigma_inv->fill(1.0);
    Evaluator evaluator(gaussians, image, sigma_inv, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, background);
    CHECK_EQ(evaluator.loglike_pixel(), doctest::Approx(-level * level * n_rows * n_cols / 2));

    auto background_large = std::make_shared<Image>(n_rows, n_cols);
    CHECK_THROWS_AS(Evaluator(gaussians, image, sigma_inv, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, nullptr, background_large),
                    std::runtime_error);
}

TEST_CASE("Evaluator Jacobian without data") {
    const size_t n_rows = 5, n_cols = 4;
    auto gaussians = make_gaussians(2.0);
    auto data = std::make_shared<Image>(n_rows, n_cols);
    auto sigma_inv = std::make_shared<Image>(n_rows, n_cols);
    sigma_inv->fill(1.0);

    std::vector<std::shared_ptr<ImageArray>> jacobians;
    for (size_t i = 0; i < 2; ++i) {
        ImageArray::Data images;
        for (size_t p = 0; p < g2d::N_PARAMS_GAUSS2D; ++p) {
            images.push_back(std::make_shared<Image>(n_rows, n_cols));
        }
        jacobians.push_back(std::make_shared<ImageArray>(&images));
    }
    Evaluator(gaussians, data, sigma_inv, nullptr, nullptr, jacobians[0]).loglike_pixel();
    Evaluator(gaussians, nullptr, nullptr, nullptr, nullptr, jacobians[1]).loglike_pixel();
    for (size_t p = 0; p < g2d::N_PARAMS_GAUSS2D; ++p) {
        double sum = 0;
        for (size_t row = 0; row < n_rows; ++row) {
            for (size_t col = 0; col < n_cols; ++col) {
                const double value = jacobians[0]->at(p).get_value(row, col);
                CHECK_EQ(jacobians[1]->at(p).get_value(row, col), value);
                sum += std::abs(value);
            }
        }
        CHECK_GT(sum, 0);
    }
}

TEST_CASE("Evaluator Jacobian and gradient of the likelihood") {
    const size_t n_rows = 7, n_cols = 9, n_gaussians = 3;
    auto coordsys = std::make_shared<g2d::CoordinateSystem>(1., 1., 10., -3.);
    g2d::ConvolvedGaussians::Data data_gaussians;
    for (size_t g = 0; g < n_gaussians; ++g) {
        data_gaussians.push_back(std::make_shared<g2d::ConvolvedGaussian>(
                std::make_shared<const g2d::Gaussian>(
                        std::make_shared<g2d::Centroid>(14.2 + 0.4 * g, 0.6 - 0.3 * g),
                        std::make_shared<g2d::Ellipse>(1.5 + g, 1.2 + 0.5 * g, 0.3 - 0.2 * g),
                        std::make_shared<g2d::GaussianIntegralValue>(2.0 + g)),
                std::make_shared<const g2d::Gaussian>(std::make_shared<g2d::Centroid>(0, 0),
                                                      std::make_shared<g2d::Ellipse>(1.1, 0.9, -0.1),
                                                      std::make_shared<g2d::GaussianIntegralValue>(0.7))));
    }
    auto gaussians = std::make_shared<const g2d::ConvolvedGaussians>(data_gaussians);

    // All Gaussians share a centroid, the last two also share an ellipse, and index 0 takes fixed parameters.
    // The extra parameter depends on the integral and on both sizes.
    const std::vector<std::vector<size_t>> map
            = {{1, 2, 3, 4, 5, 0}, {1, 2, 6, 7, 8, 9}, {1, 2, 10, 7, 8, 9}};
    const size_t idx_extra = 11, n_params = 12;
    auto grad_param_map = std::make_shared<Indices>(n_gaussians, g2d::N_PARAMS_GAUSS2D);
    auto grad_param_factor = std::make_shared<Image>(n_gaussians, g2d::N_PARAMS_GAUSS2D);
    auto extra_param_map = std::make_shared<Indices>(n_gaussians, g2d::N_EXTRA_MAP);
    auto extra_param_factor = std::make_shared<Image>(n_gaussians, g2d::N_EXTRA_FACTOR);
    for (size_t g = 0; g < n_gaussians; ++g) {
        for (size_t p = 0; p < g2d::N_PARAMS_GAUSS2D; ++p) {
            grad_param_map->set_value(g, p, map[g][p]);
            grad_param_factor->set_value(g, p, map[g][p] == 0 ? 0 : 1.5 + 0.1 * p - 0.3 * g);
        }
        extra_param_map->set_value(g, 0, g);
        extra_param_map->set_value(g, 1, idx_extra);
        for (size_t p = 0; p < g2d::N_EXTRA_FACTOR; ++p) {
            extra_param_factor->set_value(g, p, 0.4 - 0.3 * p + 0.2 * g);
        }
    }

    auto data = std::make_shared<Image>(n_rows, n_cols, nullptr, coordsys);
    auto sigma_inv = std::make_shared<Image>(n_rows, n_cols, nullptr, coordsys);
    for (size_t row = 0; row < n_rows; ++row) {
        for (size_t col = 0; col < n_cols; ++col) {
            data->set_value(row, col, 0.01 * ((3 * row + 5 * col) % 7));
            sigma_inv->set_value(row, col, 2.0 + 0.1 * row - 0.05 * col);
        }
    }

    ImageArray::Data images;
    for (size_t p = 0; p < n_params; ++p) {
        images.push_back(std::make_shared<Image>(n_rows, n_cols, nullptr, coordsys));
        // The evaluator has to overwrite the values of all parameters
        images.back()->fill(p < n_params - 1 ? 3. : 5.);
    }
    auto jacobian = std::make_shared<ImageArray>(&images);
    auto output = std::make_shared<Image>(n_rows, n_cols, nullptr, coordsys);
    auto residual = std::make_shared<Image>(n_rows, n_cols, nullptr, coordsys);
    const double loglike = Evaluator(gaussians, data, sigma_inv, output, residual, jacobian, grad_param_map,
                                     grad_param_factor, extra_param_map, extra_param_factor)
                                   .loglike_pixel();

    ImageArray::Data data_grad = {std::make_shared<Image>(1, n_params)};
    auto grad = std::make_shared<ImageArray>(&data_grad);
    const double loglike_grad = Evaluator(gaussians, data, sigma_inv, nullptr, nullptr, grad, grad_param_map,
                                          grad_param_factor, extra_param_map, extra_param_factor)
                                        .loglike_pixel();
    CHECK_EQ(loglike, doctest::Approx(loglike_grad).epsilon(1e-12));

    double sum_chi_sq = 0;
    std::vector<double> sums(n_params, 0.);
    for (size_t row = 0; row < n_rows; ++row) {
        for (size_t col = 0; col < n_cols; ++col) {
            const double chi = residual->get_value(row, col);
            CHECK_EQ(chi, doctest::Approx((data->get_value(row, col) - output->get_value(row, col))
                                          * sigma_inv->get_value(row, col)));
            sum_chi_sq += chi * chi;
            for (size_t p = 1; p < n_params; ++p) sums[p] += chi * jacobian->at(p).get_value(row, col);
        }
    }
    CHECK_EQ(loglike, doctest::Approx(-sum_chi_sq / 2));
    for (size_t p = 1; p < n_params; ++p) {
        CHECK_NE(sums[p], 0);
        CHECK_EQ(sums[p], doctest::Approx(grad->at(0).get_value(0, p)).epsilon(1e-10));
    }

    // The data are read before the model is written to the same image
    const double loglike_in_place = Evaluator(gaussians, data, sigma_inv, data).loglike_pixel();
    CHECK_EQ(loglike_in_place, loglike);
    CHECK_EQ(data->get_value(2, 3), output->get_value(2, 3));
}

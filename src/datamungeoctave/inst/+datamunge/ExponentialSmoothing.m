classdef ExponentialSmoothing < datamunge.NativeObject
  % ExponentialSmoothing  C++ class datamunge::stats::ExponentialSmoothing.
  %
  %   obj = datamunge.ExponentialSmoothing (y)
  %   obj = datamunge.ExponentialSmoothing (y, options)
  %
  %   Methods:
  %     options  C++ datamunge::stats::ExponentialSmoothing::options.
  %     alpha  C++ datamunge::stats::ExponentialSmoothing::alpha.
  %     beta  C++ datamunge::stats::ExponentialSmoothing::beta.
  %     gamma  C++ datamunge::stats::ExponentialSmoothing::gamma.
  %     phi  C++ datamunge::stats::ExponentialSmoothing::phi.
  %     observations  C++ datamunge::stats::ExponentialSmoothing::observations.
  %     sse  C++ datamunge::stats::ExponentialSmoothing::sse.
  %     sigma2  C++ datamunge::stats::ExponentialSmoothing::sigma2.
  %     log_likelihood  C++ datamunge::stats::ExponentialSmoothing::log_likelihood.
  %     aic  C++ datamunge::stats::ExponentialSmoothing::aic.
  %     bic  C++ datamunge::stats::ExponentialSmoothing::bic.
  %     fitted_values  In-sample one-step-ahead fitted values, aligned to the input series. The warm-up prefix used to set initial states (see class docs) is copied from the observed values (residual exactly zero there).
  %     residuals  C++ datamunge::stats::ExponentialSmoothing::residuals.
  %     forecast  Point forecasts for the next `horizon` periods.
  %     components  Smoothed level, trend and seasonal states after each observation.
  %     forecast_standard_errors  Standard errors of the point forecasts for an additive model.
  %
  %   C++: class datamunge::stats::ExponentialSmoothing
  methods
    function obj = ExponentialSmoothing (varargin)
      % ExponentialSmoothing  Construct a C++ datamunge::stats::ExponentialSmoothing.
      %
      %   obj = datamunge.ExponentialSmoothing (y)
      %   obj = datamunge.ExponentialSmoothing (y, options)
      %
      %   Inputs:
      %     y  double vector
      %     options  datamunge.ExponentialSmoothingOptions, default the C++ default
      %
      %   C++: datamunge::stats::ExponentialSmoothing::ExponentialSmoothing(const std::vector<double> & y, ExponentialSmoothingOptions options = {})
      obj@datamunge.NativeObject(struct('rosetta_skip__', true));
      if nargin == 1 && isstruct (varargin{1}) && isfield (varargin{1}, 'rosetta_skip__')
        return;
      end
      __datamunge__(-2, obj, 2397, false, varargin{:});
    end
    function r = options (obj)
      % options  C++ datamunge::stats::ExponentialSmoothing::options.
      %
      %   r = obj.options ()
      %
      %   Output:
      %     r  datamunge.ExponentialSmoothingOptions
      %
      %   C++: const ExponentialSmoothingOptions & datamunge::stats::ExponentialSmoothing::options() const
      r = __datamunge__(2381, obj);
    end
    function r = alpha (obj)
      % alpha  C++ datamunge::stats::ExponentialSmoothing::alpha.
      %
      %   r = obj.alpha ()
      %
      %   Output:
      %     r  double
      %
      %   C++: double datamunge::stats::ExponentialSmoothing::alpha() const
      r = __datamunge__(2382, obj);
    end
    function r = beta (obj)
      % beta  C++ datamunge::stats::ExponentialSmoothing::beta.
      %
      %   r = obj.beta ()
      %
      %   Output:
      %     r  double
      %
      %   C++: double datamunge::stats::ExponentialSmoothing::beta() const
      r = __datamunge__(2383, obj);
    end
    function r = gamma (obj)
      % gamma  C++ datamunge::stats::ExponentialSmoothing::gamma.
      %
      %   r = obj.gamma ()
      %
      %   Output:
      %     r  double
      %
      %   C++: double datamunge::stats::ExponentialSmoothing::gamma() const
      r = __datamunge__(2384, obj);
    end
    function r = phi (obj)
      % phi  C++ datamunge::stats::ExponentialSmoothing::phi.
      %
      %   r = obj.phi ()
      %
      %   Output:
      %     r  double
      %
      %   C++: double datamunge::stats::ExponentialSmoothing::phi() const
      r = __datamunge__(2385, obj);
    end
    function r = observations (obj)
      % observations  C++ datamunge::stats::ExponentialSmoothing::observations.
      %
      %   r = obj.observations ()
      %
      %   Output:
      %     r  integer
      %
      %   C++: std::size_t datamunge::stats::ExponentialSmoothing::observations() const
      r = __datamunge__(2386, obj);
    end
    function r = sse (obj)
      % sse  C++ datamunge::stats::ExponentialSmoothing::sse.
      %
      %   r = obj.sse ()
      %
      %   Output:
      %     r  double
      %
      %   C++: double datamunge::stats::ExponentialSmoothing::sse() const
      r = __datamunge__(2387, obj);
    end
    function r = sigma2 (obj)
      % sigma2  C++ datamunge::stats::ExponentialSmoothing::sigma2.
      %
      %   r = obj.sigma2 ()
      %
      %   Output:
      %     r  double
      %
      %   C++: double datamunge::stats::ExponentialSmoothing::sigma2() const
      r = __datamunge__(2388, obj);
    end
    function r = log_likelihood (obj)
      % log_likelihood  C++ datamunge::stats::ExponentialSmoothing::log_likelihood.
      %
      %   r = obj.log_likelihood ()
      %
      %   Output:
      %     r  double
      %
      %   C++: double datamunge::stats::ExponentialSmoothing::log_likelihood() const
      r = __datamunge__(2389, obj);
    end
    function r = aic (obj)
      % aic  C++ datamunge::stats::ExponentialSmoothing::aic.
      %
      %   r = obj.aic ()
      %
      %   Output:
      %     r  double
      %
      %   C++: double datamunge::stats::ExponentialSmoothing::aic() const
      r = __datamunge__(2390, obj);
    end
    function r = bic (obj)
      % bic  C++ datamunge::stats::ExponentialSmoothing::bic.
      %
      %   r = obj.bic ()
      %
      %   Output:
      %     r  double
      %
      %   C++: double datamunge::stats::ExponentialSmoothing::bic() const
      r = __datamunge__(2391, obj);
    end
    function r = fitted_values (obj)
      % fitted_values  In-sample one-step-ahead fitted values, aligned to the input series. The warm-up prefix used to set initial states (see class docs) is copied from the observed values (residual exactly zero there).
      %
      %   r = obj.fitted_values ()
      %
      %   Output:
      %     r  double vector
      %
      %   C++: const std::vector<double> & datamunge::stats::ExponentialSmoothing::fitted_values() const
      r = __datamunge__(2392, obj);
    end
    function r = residuals (obj)
      % residuals  C++ datamunge::stats::ExponentialSmoothing::residuals.
      %
      %   r = obj.residuals ()
      %
      %   Output:
      %     r  double vector
      %
      %   C++: const std::vector<double> & datamunge::stats::ExponentialSmoothing::residuals() const
      r = __datamunge__(2393, obj);
    end
    function r = forecast (obj, horizon)
      % forecast  Point forecasts for the next `horizon` periods.
      %
      %   r = obj.forecast (horizon)
      %
      %   Inputs:
      %     horizon  integer
      %
      %   Output:
      %     r  double vector
      %
      %   C++: std::vector<double> datamunge::stats::ExponentialSmoothing::forecast(std::size_t horizon) const
      r = __datamunge__(2394, obj, horizon);
    end
    function r = components (obj)
      % components  Smoothed level, trend and seasonal states after each observation.
      %
      %   r = obj.components ()
      %
      %   Example:
      %     const dm::stats::ExponentialSmoothing fit({1, 2, 3, 4, 5, 6}, {.alpha = 0.5});
      %     std::println("{}", fit.components().level.size()); // 6
      %
      %   Output:
      %     r  datamunge.ExponentialSmoothingComponents: The states, aligned to the input series.
      %
      %   C++: const ExponentialSmoothingComponents & datamunge::stats::ExponentialSmoothing::components() const
      r = __datamunge__(2395, obj);
    end
    function r = forecast_standard_errors (obj, horizon)
      % forecast_standard_errors  Standard errors of the point forecasts for an additive model.
      %
      %   r = obj.forecast_standard_errors (horizon)
      %
      %   Written in innovations state-space form, an additive model (no multiplicative season)
      %   has h-step forecast variance `\sigma^2\{1+\sum_{j=1}^{h-1}c_j^2\}` with
      %   `c_j=\alpha+\beta^*\phi_j+\gamma^*d_{j}`, where `\beta^*=\alpha\beta` and
      %   `\gamma^*=\gamma(1-\alpha)` convert this class's error-correction parameters,
      %   `\phi_j=\sum_{i=1}^j\phi^i` (j without damping, 0 without a trend), and `d_j` is 1
      %   when j is a multiple of the period (Hyndman et al. 2008, table 6.1, class 1).
      %
      %   Example:
      %     const dm::stats::ExponentialSmoothing fit({1, 3, 2, 4, 3, 5}, {.alpha = 0.5});
      %     const auto se = fit.forecast_standard_errors(2);
      %     std::println("{:.4f}", se[1] * se[1] / (se[0] * se[0])); // 1.2500
      %
      %   References:
      %   - R. J. Hyndman, A. B. Koehler, J. K. Ord and R. D. Snyder (2008). *Forecasting with
      %     Exponential Smoothing: The State Space Approach*, chapter 6. Springer.
      %     doi:10.1007/978-3-540-71918-2
      %
      %   Inputs:
      %     horizon  integer: Number of steps.
      %
      %   Output:
      %     r  double vector: One standard error per step.
      %
      %   Errors:
      %     datamunge:invalid_argument  For multiplicative seasonality, which has no closed form. (C++ std::invalid_argument)
      %
      %   C++: std::vector<double> datamunge::stats::ExponentialSmoothing::forecast_standard_errors(std::size_t horizon) const
      r = __datamunge__(2396, obj, horizon);
    end
  end
end
% Generated by Rosetta from datamungeoctave/rosetta/bindings.hpp: class datamunge::stats::ExponentialSmoothing. Do not edit.

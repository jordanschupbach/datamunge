classdef ParticleFilter < datamunge.NativeObject
  % ParticleFilter  A bootstrap particle filter (Sequential Importance Resampling): the fully general, non-Gaussian generalization of the Kalman family -- represents the state's entire posterior distribution as a weighted swarm of sample points rather than assuming any particular family of distribution (Gaussian, etc.), so it remains correct even for strongly non-Gaussian or multimodal posteriors where every other filter in this module (which all assume approximately-Gaussian beliefs) can fail. Costs scale with particle count and can need many particles in high dimensions ("the curse of dimensionality" for particle filters) -- EnsembleKalmanFilter is usually preferred for high-dimensional problems where the Gaussian assumption is acceptable.
  %
  %   obj = datamunge.ParticleFilter (f, h, Q, R, x0, P0)
  %   obj = datamunge.ParticleFilter (f, h, Q, R, x0, P0, num_particles)
  %   obj = datamunge.ParticleFilter (f, h, Q, R, x0, P0, num_particles, seed)
  %
  %   Methods:
  %     predict  Propagates every particle through the nonlinear f, each perturbed by an independently-sampled draw from N(0, Q). Weights are untouched (the transition density cancels out of the importance weight for this proposal, the standard bootstrap-filter simplification).
  %     update  Reweights every particle by its Gaussian (N(h(x), R)) observation likelihood given `z`, normalizes the weights, then resamples the whole swarm from the resulting weighted distribution (multinomial resampling, done unconditionally every step -- simpler than the adaptive "resample only when the effective sample size drops" scheme real-time systems often use, at the cost of extra Monte Carlo noise from resampling more often than strictly necessary).
  %     particles  The current particles (after the last resampling, or the initial draw).
  %     weights  The current normalized weights (uniform after resampling).
  %     weighted_particles  The particles of the last update() as they were weighted, before resampling. Empty before the first update().
  %     weighted_weights  The normalized weights of the last update() before resampling. Empty before the first update().
  %     effective_sample_size  Effective sample size 1 / Σ wᵢ² of the last update's weights (the particle count before the first update).
  %     state  C++ datamunge::filter::ParticleFilter::state.
  %     covariance  C++ datamunge::filter::ParticleFilter::covariance.
  %     filter  C++ datamunge::filter::ParticleFilter::filter.
  %
  %   C++: class datamunge::filter::ParticleFilter
  methods
    function obj = ParticleFilter (varargin)
      % ParticleFilter  Construct a C++ datamunge::filter::ParticleFilter.
      %
      %   obj = datamunge.ParticleFilter (f, h, Q, R, x0, P0)
      %   obj = datamunge.ParticleFilter (f, h, Q, R, x0, P0, num_particles)
      %   obj = datamunge.ParticleFilter (f, h, Q, R, x0, P0, num_particles, seed)
      %
      %   Inputs:
      %     f  datamunge.VectorFunction
      %     h  datamunge.VectorFunction
      %     Q  double matrix (rows)
      %     R  double matrix (rows)
      %     x0  double vector
      %     P0  double matrix (rows)
      %     num_particles  integer, default 200
      %     seed  integer, default 42
      %
      %   C++: datamunge::filter::ParticleFilter::ParticleFilter(VectorFunction & f, VectorFunction & h, std::vector<std::vector<double>> Q, std::vector<std::vector<double>> R, std::vector<double> x0, std::vector<std::vector<double>> P0, int num_particles = 200, unsigned int seed = 42)
      obj@datamunge.NativeObject(struct('rosetta_skip__', true));
      if nargin == 1 && isstruct (varargin{1}) && isfield (varargin{1}, 'rosetta_skip__')
        return;
      end
      __datamunge__(-2, obj, 1105, false, varargin{:});
    end
    function predict (obj)
      % predict  Propagates every particle through the nonlinear f, each perturbed by an independently-sampled draw from N(0, Q). Weights are untouched (the transition density cancels out of the importance weight for this proposal, the standard bootstrap-filter simplification).
      %
      %   obj.predict ()
      %
      %   C++: void datamunge::filter::ParticleFilter::predict()
      __datamunge__(1095, obj);
    end
    function update (obj, z)
      % update  Reweights every particle by its Gaussian (N(h(x), R)) observation likelihood given `z`, normalizes the weights, then resamples the whole swarm from the resulting weighted distribution (multinomial resampling, done unconditionally every step -- simpler than the adaptive "resample only when the effective sample size drops" scheme real-time systems often use, at the cost of extra Monte Carlo noise from resampling more often than strictly necessary).
      %
      %   obj.update (z)
      %
      %   Inputs:
      %     z  double vector
      %
      %   C++: void datamunge::filter::ParticleFilter::update(const std::vector<double> & z)
      __datamunge__(1096, obj, z);
    end
    function r = particles (obj)
      % particles  The current particles (after the last resampling, or the initial draw).
      %
      %   r = obj.particles ()
      %
      %   Example:
      %     struct Id : dm::filter::VectorFunction { std::vector<double> evaluate(const std::vector<double>& x) override { return x; } } f, h;
      %     dm::filter::ParticleFilter pf(f, h, {{1}}, {{1}}, {0}, {{1}}, 50);
      %     pf.predict(); pf.update({0.5});
      %     std::println("{} {}", pf.particles().size(), pf.effective_sample_size() <= 50); // 50 true
      %
      %   Output:
      %     r  double matrix (rows): One state vector per particle.
      %
      %   C++: const std::vector<std::vector<double>> & datamunge::filter::ParticleFilter::particles() const
      %
      %   See also: datamunge.weights(), datamunge.weighted_particles()
      r = __datamunge__(1097, obj);
    end
    function r = weights (obj)
      % weights  The current normalized weights (uniform after resampling).
      %
      %   r = obj.weights ()
      %
      %   Output:
      %     r  double vector: One weight per particle.
      %
      %   C++: const std::vector<double> & datamunge::filter::ParticleFilter::weights() const
      %
      %   See also: datamunge.particles()
      r = __datamunge__(1098, obj);
    end
    function r = weighted_particles (obj)
      % weighted_particles  The particles of the last update() as they were weighted, before resampling. Empty before the first update().
      %
      %   r = obj.weighted_particles ()
      %
      %   Output:
      %     r  double matrix (rows): One state vector per particle.
      %
      %   C++: const std::vector<std::vector<double>> & datamunge::filter::ParticleFilter::weighted_particles() const
      %
      %   See also: datamunge.weighted_weights(), datamunge.effective_sample_size()
      r = __datamunge__(1099, obj);
    end
    function r = weighted_weights (obj)
      % weighted_weights  The normalized weights of the last update() before resampling. Empty before the first update().
      %
      %   r = obj.weighted_weights ()
      %
      %   Output:
      %     r  double vector: One weight per particle, summing to 1.
      %
      %   C++: const std::vector<double> & datamunge::filter::ParticleFilter::weighted_weights() const
      %
      %   See also: datamunge.weighted_particles(), datamunge.effective_sample_size()
      r = __datamunge__(1100, obj);
    end
    function r = effective_sample_size (obj)
      % effective_sample_size  Effective sample size 1 / Σ wᵢ² of the last update's weights (the particle count before the first update).
      %
      %   r = obj.effective_sample_size ()
      %
      %   References:
      %   - A. Kong, J. S. Liu and W. H. Wong (1994). Sequential imputations and Bayesian missing data problems. JASA 89, 278–288.
      %
      %   Output:
      %     r  double: A value between 1 and the particle count.
      %
      %   C++: double datamunge::filter::ParticleFilter::effective_sample_size() const
      %
      %   See also: datamunge.weighted_weights()
      r = __datamunge__(1101, obj);
    end
    function r = state (obj)
      % state  C++ datamunge::filter::ParticleFilter::state.
      %
      %   r = obj.state ()
      %
      %   Output:
      %     r  double vector
      %
      %   C++: std::vector<double> datamunge::filter::ParticleFilter::state() const
      r = __datamunge__(1102, obj);
    end
    function r = covariance (obj)
      % covariance  C++ datamunge::filter::ParticleFilter::covariance.
      %
      %   r = obj.covariance ()
      %
      %   Output:
      %     r  double matrix (rows)
      %
      %   C++: std::vector<std::vector<double>> datamunge::filter::ParticleFilter::covariance() const
      r = __datamunge__(1103, obj);
    end
    function r = filter (obj, measurements)
      % filter  C++ datamunge::filter::ParticleFilter::filter.
      %
      %   r = obj.filter (measurements)
      %
      %   Inputs:
      %     measurements  double matrix (rows)
      %
      %   Output:
      %     r  cell array of datamunge.KalmanState
      %
      %   C++: std::vector<KalmanState> datamunge::filter::ParticleFilter::filter(const std::vector<std::vector<double>> & measurements)
      r = __datamunge__(1104, obj, measurements);
    end
  end
end
% Generated by Rosetta from datamungeoctave/rosetta/bindings.hpp: class datamunge::filter::ParticleFilter. Do not edit.

classdef KalmanFilter < datamunge.NativeObject
  % KalmanFilter  Owned fixed-model linear covariance Kalman filter with optional full RTS smoothing. Models x_k=F*x_(k-1)+w and z_k=H*x_k+v with caller-supplied Q/R covariance. Inputs are copied; predict/update mutate this instance, independent copies evolve separately. Concurrent mutation requires synchronization. Shape checks do not establish finite values, covariance PSD, noise independence or valid probability assumptions: those remain caller preconditions. Uses explicit LU inverses and simplified covariance updates, not a Joseph/square-root method. Under a valid linear Gaussian model the mean is conditional MMSE; floating output is approximate. No universal realized-error or numerical PSD guarantee.
  %
  %   obj = datamunge.KalmanFilter (F, H, Q, R, x0, P0)
  %
  %   Example:
  %     dm::filter::KalmanFilter k({{1}},{{1}},{{1}},{{3}},{0},{{4}});
  %     k.predict();k.update({2});std::print("{}\n",k.state()[0]); // 1.25
  %
  %   References:
  %   - Kalman(1960), A New Approach to Linear Filtering and Prediction Problems,
  %     https://doi.org/10.1115/1.3662552.
  %   - Rauch,Tung,Striebel(1965), Maximum likelihood estimates of linear dynamic
  %     systems, https://doi.org/10.2514/3.3166.
  %
  %   Methods:
  %     predict  Predict x=F*x and P=F*P*F^T+Q once, mutating the current state. Matrix arithmetic is ordinary floating point; nonfinite results propagate. O(n^3) dense work/O(n^2) temporaries; no rollback guarantee on exceptions.
  %     update  Correct from z using innovation covariance, LU gain and simplified posterior covariance. Computes y=z-H*x,S=H*P*H^T+R,K=P*H^T*S^-1, then x+=K*y and P=(I-K*H)*P. Requires finite statistically valid inputs/invertible S; shape validation alone does not ensure those properties. Rounding may lose symmetry/PSD; not Joseph form. Mutates state without rollback guarantee.
  %     state  Copy the current state mean without another filter update.
  %     covariance  Copy the current covariance without recomputing a filter update.
  %     filter  Predict then correct every observation in order, owning actual posterior states. Empty input returns empty and leaves state unchanged. Ends at the final posterior, so repeated calls continue this instance rather than restarting. O(T) dense filter steps plus O(T*n^2) owned output; input remains unchanged. A later invalid measurement can follow already committed predictions/updates; failure does not roll the whole sequence back.
  %     smooth  Execute one actual forward pass and an RTS backward pass on the full sequence. Owns actual prediction/posterior arrays during execution, then returns causal and smoothed means/covariances. No repeated-prefix runs. Leaves this filter at its final forward posterior. Empty input returns empty unchanged. Exact-model conditional covariance reduces; realized error need not decrease on every sequence. Ordinary matrix arithmetic can lose symmetry/PSD. O(T) dense steps/backward solves, O(T*n^2) intermediate/output storage.
  %
  %   C++: class datamunge::filter::KalmanFilter
  %
  %   See also: datamunge.filter(), datamunge.smooth(), datamunge.KalmanState
  methods
    function obj = KalmanFilter (varargin)
      % KalmanFilter  Construct a C++ datamunge::filter::KalmanFilter.
      %
      %   obj = datamunge.KalmanFilter (F, H, Q, R, x0, P0)
      %
      %   Example:
      %     const dm::filter::KalmanFilter k({{1}},{{1}},{{1}},{{1}},{0},{{2}});
      %     std::print("{}\n",k.covariance()[0][0]); // 2
      %
      %   Copy a fixed linear model and initial state, validating matrix dimensions. No finite/covariance-definiteness checks are added; the caller supplies statistically valid finite matrices and invertible required innovation/prediction covariances. O(n*n+m*n+m*m) copied model/state storage for n state and m observation dimensions.
      %
      %   Inputs:
      %     F  double matrix (rows): Owned n-by-n transition matrix.
      %     H  double matrix (rows): Owned m-by-n observation matrix.
      %     Q  double matrix (rows): Owned n-by-n process covariance.
      %     R  double matrix (rows): Owned m-by-m observation covariance.
      %     x0  double vector: Owned initial length-n state mean.
      %     P0  double matrix (rows): Owned initial n-by-n state covariance.
      %
      %   Errors:
      %     datamunge:invalid_argument  On ragged/incompatible matrix shapes. (C++ std::invalid_argument)
      %     datamunge:allocation  On model/state allocation failure. (C++ std::bad_alloc)
      %
      %   C++: datamunge::filter::KalmanFilter::KalmanFilter(std::vector<std::vector<double>> F, std::vector<std::vector<double>> H, std::vector<std::vector<double>> Q, std::vector<std::vector<double>> R, std::vector<double> x0, std::vector<std::vector<double>> P0)
      obj@datamunge.NativeObject(struct('rosetta_skip__', true));
      if nargin == 1 && isstruct (varargin{1}) && isfield (varargin{1}, 'rosetta_skip__')
        return;
      end
      __datamunge__(-2, obj, 1074, false, varargin{:});
    end
    function predict (obj)
      % predict  Predict x=F*x and P=F*P*F^T+Q once, mutating the current state. Matrix arithmetic is ordinary floating point; nonfinite results propagate. O(n^3) dense work/O(n^2) temporaries; no rollback guarantee on exceptions.
      %
      %   obj.predict ()
      %
      %   Example:
      %     dm::filter::KalmanFilter k({{1}},{{1}},{{1}},{{1}},{2},{{4}});k.predict();
      %     std::print("{}\n",k.covariance()[0][0]); // 5
      %
      %   Errors:
      %     datamunge:allocation  On temporary allocation failure. (C++ std::bad_alloc)
      %
      %   C++: void datamunge::filter::KalmanFilter::predict()
      %
      %   See also: datamunge.update()
      __datamunge__(1068, obj);
    end
    function update (obj, z)
      % update  Correct from z using innovation covariance, LU gain and simplified posterior covariance. Computes y=z-H*x,S=H*P*H^T+R,K=P*H^T*S^-1, then x+=K*y and P=(I-K*H)*P. Requires finite statistically valid inputs/invertible S; shape validation alone does not ensure those properties. Rounding may lose symmetry/PSD; not Joseph form. Mutates state without rollback guarantee.
      %
      %   obj.update (z)
      %
      %   Example:
      %     dm::filter::KalmanFilter k({{1}},{{1}},{{1}},{{3}},{0},{{5}});k.update({2});
      %     std::print("{}\n",k.state()[0]); // 1.25
      %
      %   Inputs:
      %     z  double vector: Borrowed length-m observation, unchanged by this call.
      %
      %   Errors:
      %     datamunge:invalid_argument  On observation dimension mismatch. (C++ std::invalid_argument)
      %     datamunge:native  On LU failure under its implementation contract. (C++ std::runtime_error)
      %     datamunge:allocation  On temporary allocation failure. (C++ std::bad_alloc)
      %
      %   C++: void datamunge::filter::KalmanFilter::update(const std::vector<double> & z)
      %
      %   See also: datamunge.predict()
      __datamunge__(1069, obj, z);
    end
    function r = state (obj)
      % state  Copy the current state mean without another filter update.
      %
      %   r = obj.state ()
      %
      %   Output:
      %     r  double vector: Owned length-n current mean.
      %
      %   Errors:
      %     datamunge:allocation  On copy allocation failure. (C++ std::bad_alloc)
      %
      %   C++: std::vector<double> datamunge::filter::KalmanFilter::state() const
      r = __datamunge__(1070, obj);
    end
    function r = covariance (obj)
      % covariance  Copy the current covariance without recomputing a filter update.
      %
      %   r = obj.covariance ()
      %
      %   Output:
      %     r  double matrix (rows): Owned n-by-n current covariance.
      %
      %   Errors:
      %     datamunge:allocation  On copy allocation failure. (C++ std::bad_alloc)
      %
      %   C++: std::vector<std::vector<double>> datamunge::filter::KalmanFilter::covariance() const
      r = __datamunge__(1071, obj);
    end
    function r = filter (obj, measurements)
      % filter  Predict then correct every observation in order, owning actual posterior states. Empty input returns empty and leaves state unchanged. Ends at the final posterior, so repeated calls continue this instance rather than restarting. O(T) dense filter steps plus O(T*n^2) owned output; input remains unchanged. A later invalid measurement can follow already committed predictions/updates; failure does not roll the whole sequence back.
      %
      %   r = obj.filter (measurements)
      %
      %   Example:
      %     dm::filter::KalmanFilter k({{1}},{{1}},{{1}},{{1}},{0},{{1}});
      %     std::print("{}\n",k.filter({{1},{2}}).size()); // 2
      %
      %   Inputs:
      %     measurements  double matrix (rows): Borrowed ordered length-m observations.
      %
      %   Output:
      %     r  cell array of datamunge.KalmanState: Owned actual causal mean/covariance at every completed step.
      %
      %   Errors:
      %     datamunge:invalid_argument  On a measurement dimension mismatch. (C++ std::invalid_argument)
      %     datamunge:native  On underlying LU failure. (C++ std::runtime_error)
      %     datamunge:allocation  On temporary/output allocation failure. (C++ std::bad_alloc)
      %
      %   C++: std::vector<KalmanState> datamunge::filter::KalmanFilter::filter(const std::vector<std::vector<double>> & measurements)
      %
      %   See also: datamunge.smooth()
      r = __datamunge__(1072, obj, measurements);
    end
    function r = smooth (obj, measurements)
      % smooth  Execute one actual forward pass and an RTS backward pass on the full sequence. Owns actual prediction/posterior arrays during execution, then returns causal and smoothed means/covariances. No repeated-prefix runs. Leaves this filter at its final forward posterior. Empty input returns empty unchanged. Exact-model conditional covariance reduces; realized error need not decrease on every sequence. Ordinary matrix arithmetic can lose symmetry/PSD. O(T) dense steps/backward solves, O(T*n^2) intermediate/output storage.
      %
      %   r = obj.smooth (measurements)
      %
      %   Example:
      %     dm::filter::KalmanFilter k({{1}},{{1}},{{1}},{{1}},{0},{{1}});
      %     const auto r=k.smooth({{1},{2}});std::print("{}\n",r.filtered.back().x==r.smoothed.back().x); // true
      %
      %   References:
      %   - Rauch,Tung,Striebel(1965), https://doi.org/10.2514/3.3166.
      %
      %   Inputs:
      %     measurements  double matrix (rows): Borrowed full ordered length-m sequence.
      %
      %   Output:
      %     r  datamunge.SmoothResult: Owned actual forward and full-sequence smoothed trajectories.
      %
      %   Errors:
      %     datamunge:invalid_argument  On measurement dimension mismatch. (C++ std::invalid_argument)
      %     datamunge:native  On underlying innovation/prediction LU failure. (C++ std::runtime_error)
      %     datamunge:allocation  On intermediate/output allocation failure. (C++ std::bad_alloc)
      %
      %   C++: SmoothResult datamunge::filter::KalmanFilter::smooth(const std::vector<std::vector<double>> & measurements)
      %
      %   See also: datamunge.filter(), datamunge.SmoothResult
      r = __datamunge__(1073, obj, measurements);
    end
  end
end
% Generated by Rosetta from datamungeoctave/rosetta/bindings.hpp: class datamunge::filter::KalmanFilter. Do not edit.

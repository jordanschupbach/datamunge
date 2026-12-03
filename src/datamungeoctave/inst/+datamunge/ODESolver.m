classdef ODESolver < datamunge.NativeObject
  % ODESolver  Owned-options forward solver with canonical one-step/adaptive/PECE paths. Different solver objects own their options; concurrency also depends on the caller's RHS thread safety. Methods use local work buffers and no global state.
  %
  %   obj = datamunge.ODESolver ()
  %   obj = datamunge.ODESolver (options)
  %
  %   Example:
  %     dm::ode::ODESolver s;auto r=s.solve_builtin("exponential_decay",{1.},{1.},0.,.01);std::print("{}\n",r.t.back()); // 0.01
  %
  %   References:
  %   - NIST DLMF3.7(v), Runge-Kutta Method, https://dlmf.nist.gov/3.7.v.
  %   - J. R. Dormand and P. J. Prince(1980), A family of embedded Runge-Kutta formulae, doi:10.1016/0771-050X(80)90013-3. Native controller does not reuse FSAL and rejects nonconforming tiny trials.
  %
  %   Methods:
  %     solve  Integrate one complete checked forward initial-value problem. Complete finite nonempty y0 and finite forward span t_end>t_start with representable difference are checked before callbacks. Known method, finite positive step/abs_tol, finite rel_tol>=0 and max_step>=0 are validated, including inactive numeric controls. Each callback receives a finite fixed-dimensional stage and must return finite matching dimension; exceptions propagate. Steps must advance representable time; tiny/nonadvancing steps throw rather than loop. No absolute1e-14 endpoint skip; successful output reaches t_end. Adams uses original RK4 startup and clamped order2..4; a shortened final step uses RK4 instead of applying constant-grid coefficients to unequal spacing. RK45 does not reuse FSAL and accepts only scaled error<=1, not a tiny-step bypass. Local error control is not a certified global error, stability or energy bound. State/control/input references are not retained. Callback effects before a later error/quota failure persist; no partial solution/trace is returned. Default work policies:1000000 attempts,7000000 RHS calls,1000000 retained solution scalar entries; limits overloads allow0 to disable each policy.
  %     solve_with_limits  Integrate one complete checked forward initial-value problem. Complete finite nonempty y0 and finite forward span t_end>t_start with representable difference are checked before callbacks. Known method, finite positive step/abs_tol, finite rel_tol>=0 and max_step>=0 are validated, including inactive numeric controls. Each callback receives a finite fixed-dimensional stage and must return finite matching dimension; exceptions propagate. Steps must advance representable time; tiny/nonadvancing steps throw rather than loop. No absolute1e-14 endpoint skip; successful output reaches t_end. Adams uses original RK4 startup and clamped order2..4; a shortened final step uses RK4 instead of applying constant-grid coefficients to unequal spacing. RK45 does not reuse FSAL and accepts only scaled error<=1, not a tiny-step bypass. Local error control is not a certified global error, stability or energy bound. State/control/input references are not retained. Callback effects before a later error/quota failure persist; no partial solution/trace is returned. Default work policies:1000000 attempts,7000000 RHS calls,1000000 retained solution scalar entries; limits overloads allow0 to disable each policy.
  %     trace  Capture actual canonical forward ODE callback and step histories. Complete finite nonempty y0 and finite forward span t_end>t_start with representable difference are checked before callbacks. Known method, finite positive step/abs_tol, finite rel_tol>=0 and max_step>=0 are validated, including inactive numeric controls. Each callback receives a finite fixed-dimensional stage and must return finite matching dimension; exceptions propagate. Steps must advance representable time; tiny/nonadvancing steps throw rather than loop. No absolute1e-14 endpoint skip; successful output reaches t_end. Adams uses original RK4 startup and clamped order2..4; a shortened final step uses RK4 instead of applying constant-grid coefficients to unequal spacing. RK45 does not reuse FSAL and accepts only scaled error<=1, not a tiny-step bypass. Local error control is not a certified global error, stability or energy bound. State/control/input references are not retained. Callback effects before a later error/quota failure persist; no partial solution/trace is returned. Default work policies:1000000 attempts,7000000 RHS calls,1000000 retained solution scalar entries; limits overloads allow0 to disable each policy. Trace units root8+D(options6,times2,initialD), each accepted solution sample1+D, each callback2+2D, each actual attempt1+2D. Default1000000, 0 disables; admission precedes each retained copy/append. This is not RAM.
  %     solve_builtin  Integrate one complete checked forward initial-value problem. Complete finite nonempty y0 and finite forward span t_end>t_start with representable difference are checked before callbacks. Known method, finite positive step/abs_tol, finite rel_tol>=0 and max_step>=0 are validated, including inactive numeric controls. Each callback receives a finite fixed-dimensional stage and must return finite matching dimension; exceptions propagate. Steps must advance representable time; tiny/nonadvancing steps throw rather than loop. No absolute1e-14 endpoint skip; successful output reaches t_end. Adams uses original RK4 startup and clamped order2..4; a shortened final step uses RK4 instead of applying constant-grid coefficients to unequal spacing. RK45 does not reuse FSAL and accepts only scaled error<=1, not a tiny-step bypass. Local error control is not a certified global error, stability or energy bound. State/control/input references are not retained. Callback effects before a later error/quota failure persist; no partial solution/trace is returned. Builtins:exponential_decay(k=1,dim1),logistic_growth(r=1,K=1,dim1), harmonic_oscillator(omega=1,dim2),van_der_pol(mu=1,dim2), lorenz(sigma=10,rho=28,beta=8/3,dim3).Missing parameters use defaults; finite extras ignored. All supplied parameters finite, logistic K>0, finite omega squared required. Exact state dimension is checked before integration. Default work policies:1000000 attempts,7000000 RHS calls,1000000 retained solution scalar entries; limits overloads allow0 to disable each policy.
  %     solve_builtin_with_limits  Integrate one complete checked forward initial-value problem. Complete finite nonempty y0 and finite forward span t_end>t_start with representable difference are checked before callbacks. Known method, finite positive step/abs_tol, finite rel_tol>=0 and max_step>=0 are validated, including inactive numeric controls. Each callback receives a finite fixed-dimensional stage and must return finite matching dimension; exceptions propagate. Steps must advance representable time; tiny/nonadvancing steps throw rather than loop. No absolute1e-14 endpoint skip; successful output reaches t_end. Adams uses original RK4 startup and clamped order2..4; a shortened final step uses RK4 instead of applying constant-grid coefficients to unequal spacing. RK45 does not reuse FSAL and accepts only scaled error<=1, not a tiny-step bypass. Local error control is not a certified global error, stability or energy bound. State/control/input references are not retained. Callback effects before a later error/quota failure persist; no partial solution/trace is returned. Builtins:exponential_decay(k=1,dim1),logistic_growth(r=1,K=1,dim1), harmonic_oscillator(omega=1,dim2),van_der_pol(mu=1,dim2), lorenz(sigma=10,rho=28,beta=8/3,dim3).Missing parameters use defaults; finite extras ignored. All supplied parameters finite, logistic K>0, finite omega squared required. Exact state dimension is checked before integration. Default work policies:1000000 attempts,7000000 RHS calls,1000000 retained solution scalar entries; limits overloads allow0 to disable each policy.
  %     trace_builtin  Capture actual canonical forward ODE callback and step histories. Complete finite nonempty y0 and finite forward span t_end>t_start with representable difference are checked before callbacks. Known method, finite positive step/abs_tol, finite rel_tol>=0 and max_step>=0 are validated, including inactive numeric controls. Each callback receives a finite fixed-dimensional stage and must return finite matching dimension; exceptions propagate. Steps must advance representable time; tiny/nonadvancing steps throw rather than loop. No absolute1e-14 endpoint skip; successful output reaches t_end. Adams uses original RK4 startup and clamped order2..4; a shortened final step uses RK4 instead of applying constant-grid coefficients to unequal spacing. RK45 does not reuse FSAL and accepts only scaled error<=1, not a tiny-step bypass. Local error control is not a certified global error, stability or energy bound. State/control/input references are not retained. Callback effects before a later error/quota failure persist; no partial solution/trace is returned. Builtins:exponential_decay(k=1,dim1),logistic_growth(r=1,K=1,dim1), harmonic_oscillator(omega=1,dim2),van_der_pol(mu=1,dim2), lorenz(sigma=10,rho=28,beta=8/3,dim3).Missing parameters use defaults; finite extras ignored. All supplied parameters finite, logistic K>0, finite omega squared required. Exact state dimension is checked before integration. Default work policies:1000000 attempts,7000000 RHS calls,1000000 retained solution scalar entries; limits overloads allow0 to disable each policy. Trace units root8+D(options6,times2,initialD), each accepted solution sample1+D, each callback2+2D, each actual attempt1+2D. Default1000000, 0 disables; admission precedes each retained copy/append. This is not RAM.
  %     options  Borrow the owned validated numerical options without mutation.
  %
  %   C++: class datamunge::ode::ODESolver
  %
  %   See also: datamunge.RHS, datamunge.ODETrace
  methods
    function obj = ODESolver (varargin)
      % ODESolver  Construct a C++ datamunge::ode::ODESolver.
      %
      %   obj = datamunge.ODESolver ()
      %   obj = datamunge.ODESolver (options)
      %
      %   Example:
      %     dm::ode::ODESolver s;std::print("{}\n",s.options().step_size); // 0.01
      %
      %   References:
      %   - NIST DLMF3.7(v), Runge-Kutta Method, https://dlmf.nist.gov/3.7.v.
      %   - J. R. Dormand and P. J. Prince(1980), A family of embedded Runge-Kutta formulae, doi:10.1016/0771-050X(80)90013-3. Native controller does not reuse FSAL and rejects nonconforming tiny trials.
      %
      %   Own and validate the complete original numerical options.
      %
      %   Inputs:
      %     options  datamunge.ODEOptions, default the C++ default: Known method and finite admissible controls, defaults RK4/h.01.
      %
      %   Errors:
      %     datamunge:invalid_argument  If any complete method/numerical control fails. (C++ std::invalid_argument)
      %
      %   C++: datamunge::ode::ODESolver::ODESolver(ODEOptions options = {})
      obj@datamunge.NativeObject(struct('rosetta_skip__', true));
      if nargin == 1 && isstruct (varargin{1}) && isfield (varargin{1}, 'rosetta_skip__')
        return;
      end
      __datamunge__(-2, obj, 1506, false, varargin{:});
    end
    function r = solve (obj, rhs, y0, t_start, t_end)
      % solve  Integrate one complete checked forward initial-value problem. Complete finite nonempty y0 and finite forward span t_end>t_start with representable difference are checked before callbacks. Known method, finite positive step/abs_tol, finite rel_tol>=0 and max_step>=0 are validated, including inactive numeric controls. Each callback receives a finite fixed-dimensional stage and must return finite matching dimension; exceptions propagate. Steps must advance representable time; tiny/nonadvancing steps throw rather than loop. No absolute1e-14 endpoint skip; successful output reaches t_end. Adams uses original RK4 startup and clamped order2..4; a shortened final step uses RK4 instead of applying constant-grid coefficients to unequal spacing. RK45 does not reuse FSAL and accepts only scaled error<=1, not a tiny-step bypass. Local error control is not a certified global error, stability or energy bound. State/control/input references are not retained. Callback effects before a later error/quota failure persist; no partial solution/trace is returned. Default work policies:1000000 attempts,7000000 RHS calls,1000000 retained solution scalar entries; limits overloads allow0 to disable each policy.
      %
      %   r = obj.solve (rhs, y0, t_start, t_end)
      %
      %   Example:
      %     struct F:dm::ode::RHS{std::vector<double>evaluate(double,const std::vector<double>&y)override{return {-y[0]};}};F f;dm::ode::ODESolver s({dm::ode::StepMethod::Euler,4,.25});std::print("{}\n",s.solve(f,{1.},0.,.25).y.back()[0]); // 0.75
      %
      %   References:
      %   - NIST DLMF3.7(v), Runge-Kutta Method, https://dlmf.nist.gov/3.7.v.
      %   - J. R. Dormand and P. J. Prince(1980), A family of embedded Runge-Kutta formulae, doi:10.1016/0771-050X(80)90013-3. Native controller does not reuse FSAL and rejects nonconforming tiny trials.
      %
      %   Inputs:
      %     rhs  datamunge.RHS: Live derivative callback, finite matching-dimensional outputs required.
      %     y0  double vector: Original finite nonempty fixed-dimensional state.
      %     t_start  double: Original finite initial time.
      %     t_end  double: Original finite strictly later terminal time.
      %
      %   Output:
      %     r  datamunge.ODESolution: Owned actual ODESolution, including both requested endpoint times on success.
      %
      %   Errors:
      %     datamunge:invalid_argument  If complete controls/state/builtin or callback dimension fails. (C++ std::invalid_argument)
      %     datamunge:length_error  If complete/actual count geometry or selected policies fail. (C++ std::length_error)
      %     datamunge:arithmetic_error  If a stage/derivative/proposal or advancing time is not representable. (C++ std::overflow_error)
      %     datamunge:allocation  If owned storage allocation fails. (C++ std::bad_alloc)
      %
      %   C++: ODESolution datamunge::ode::ODESolver::solve(RHS & rhs, const std::vector<double> & y0, double t_start, double t_end) const
      %
      %   See also: datamunge.ODEAttempt, datamunge.ODEEvaluation
      r = __datamunge__(1499, obj, rhs, y0, t_start, t_end);
    end
    function r = solve_with_limits (obj, varargin)
      % solve_with_limits  Integrate one complete checked forward initial-value problem. Complete finite nonempty y0 and finite forward span t_end>t_start with representable difference are checked before callbacks. Known method, finite positive step/abs_tol, finite rel_tol>=0 and max_step>=0 are validated, including inactive numeric controls. Each callback receives a finite fixed-dimensional stage and must return finite matching dimension; exceptions propagate. Steps must advance representable time; tiny/nonadvancing steps throw rather than loop. No absolute1e-14 endpoint skip; successful output reaches t_end. Adams uses original RK4 startup and clamped order2..4; a shortened final step uses RK4 instead of applying constant-grid coefficients to unequal spacing. RK45 does not reuse FSAL and accepts only scaled error<=1, not a tiny-step bypass. Local error control is not a certified global error, stability or energy bound. State/control/input references are not retained. Callback effects before a later error/quota failure persist; no partial solution/trace is returned. Default work policies:1000000 attempts,7000000 RHS calls,1000000 retained solution scalar entries; limits overloads allow0 to disable each policy.
      %
      %   r = obj.solve_with_limits (rhs, y0, t_start, t_end)
      %   r = obj.solve_with_limits (rhs, y0, t_start, t_end, limits)
      %
      %   Example:
      %     struct F:dm::ode::RHS{std::vector<double>evaluate(double,const std::vector<double>&y)override{return {-y[0]};}};F f;dm::ode::ODESolver s;std::print("{}\n",s.solve_with_limits(f,{1.},0.,.01,{}).t.back()); // 0.01
      %
      %   References:
      %   - NIST DLMF3.7(v), Runge-Kutta Method, https://dlmf.nist.gov/3.7.v.
      %   - J. R. Dormand and P. J. Prince(1980), A family of embedded Runge-Kutta formulae, doi:10.1016/0771-050X(80)90013-3. Native controller does not reuse FSAL and rejects nonconforming tiny trials.
      %
      %   Inputs:
      %     rhs  datamunge.RHS: Live derivative callback, finite matching-dimensional outputs required.
      %     y0  double vector: Original finite nonempty fixed-dimensional state.
      %     t_start  double: Original finite initial time.
      %     t_end  double: Original finite strictly later terminal time.
      %     limits  datamunge.ODEExecutionLimits, default the C++ default: Actual work/output/history policies, defaults documented above;0 disables each.
      %
      %   Output:
      %     r  datamunge.ODESolution: Owned actual ODESolution, including both requested endpoint times on success.
      %
      %   Errors:
      %     datamunge:invalid_argument  If complete controls/state/builtin or callback dimension fails. (C++ std::invalid_argument)
      %     datamunge:length_error  If complete/actual count geometry or selected policies fail. (C++ std::length_error)
      %     datamunge:arithmetic_error  If a stage/derivative/proposal or advancing time is not representable. (C++ std::overflow_error)
      %     datamunge:allocation  If owned storage allocation fails. (C++ std::bad_alloc)
      %
      %   C++: ODESolution datamunge::ode::ODESolver::solve_with_limits(RHS & rhs, const std::vector<double> & y0, double t_start, double t_end, ODEExecutionLimits limits = {}) const
      %
      %   See also: datamunge.ODEAttempt, datamunge.ODEEvaluation
      r = __datamunge__(1500, obj, varargin{:});
    end
    function r = trace (obj, varargin)
      % trace  Capture actual canonical forward ODE callback and step histories. Complete finite nonempty y0 and finite forward span t_end>t_start with representable difference are checked before callbacks. Known method, finite positive step/abs_tol, finite rel_tol>=0 and max_step>=0 are validated, including inactive numeric controls. Each callback receives a finite fixed-dimensional stage and must return finite matching dimension; exceptions propagate. Steps must advance representable time; tiny/nonadvancing steps throw rather than loop. No absolute1e-14 endpoint skip; successful output reaches t_end. Adams uses original RK4 startup and clamped order2..4; a shortened final step uses RK4 instead of applying constant-grid coefficients to unequal spacing. RK45 does not reuse FSAL and accepts only scaled error<=1, not a tiny-step bypass. Local error control is not a certified global error, stability or energy bound. State/control/input references are not retained. Callback effects before a later error/quota failure persist; no partial solution/trace is returned. Default work policies:1000000 attempts,7000000 RHS calls,1000000 retained solution scalar entries; limits overloads allow0 to disable each policy. Trace units root8+D(options6,times2,initialD), each accepted solution sample1+D, each callback2+2D, each actual attempt1+2D. Default1000000, 0 disables; admission precedes each retained copy/append. This is not RAM.
      %
      %   r = obj.trace (rhs, y0, t_start, t_end)
      %   r = obj.trace (rhs, y0, t_start, t_end, limits)
      %
      %   Example:
      %     struct F:dm::ode::RHS{std::vector<double>evaluate(double,const std::vector<double>&y)override{return {-y[0]};}};F f;dm::ode::ODESolver s;std::print("{}\n",s.trace(f,{1.},0.,.01).evaluations.size()); // 4
      %
      %   References:
      %   - NIST DLMF3.7(v), Runge-Kutta Method, https://dlmf.nist.gov/3.7.v.
      %   - J. R. Dormand and P. J. Prince(1980), A family of embedded Runge-Kutta formulae, doi:10.1016/0771-050X(80)90013-3. Native controller does not reuse FSAL and rejects nonconforming tiny trials.
      %
      %   Inputs:
      %     rhs  datamunge.RHS: Live derivative callback, finite matching-dimensional outputs required.
      %     y0  double vector: Original finite nonempty fixed-dimensional state.
      %     t_start  double: Original finite initial time.
      %     t_end  double: Original finite strictly later terminal time.
      %     limits  datamunge.ODEExecutionLimits, default the C++ default: Actual work/output/history policies, defaults documented above;0 disables each.
      %
      %   Output:
      %     r  datamunge.ODETrace: Owned actual ODETrace, including both requested endpoint times on success.
      %
      %   Errors:
      %     datamunge:invalid_argument  If complete controls/state/builtin or callback dimension fails. (C++ std::invalid_argument)
      %     datamunge:length_error  If complete/actual count geometry or selected policies fail. (C++ std::length_error)
      %     datamunge:arithmetic_error  If a stage/derivative/proposal or advancing time is not representable. (C++ std::overflow_error)
      %     datamunge:allocation  If owned storage allocation fails. (C++ std::bad_alloc)
      %
      %   C++: ODETrace datamunge::ode::ODESolver::trace(RHS & rhs, const std::vector<double> & y0, double t_start, double t_end, ODEExecutionLimits limits = {}) const
      %
      %   See also: datamunge.ODEAttempt, datamunge.ODEEvaluation
      r = __datamunge__(1501, obj, varargin{:});
    end
    function r = solve_builtin (obj, system, params, y0, t_start, t_end)
      % solve_builtin  Integrate one complete checked forward initial-value problem. Complete finite nonempty y0 and finite forward span t_end>t_start with representable difference are checked before callbacks. Known method, finite positive step/abs_tol, finite rel_tol>=0 and max_step>=0 are validated, including inactive numeric controls. Each callback receives a finite fixed-dimensional stage and must return finite matching dimension; exceptions propagate. Steps must advance representable time; tiny/nonadvancing steps throw rather than loop. No absolute1e-14 endpoint skip; successful output reaches t_end. Adams uses original RK4 startup and clamped order2..4; a shortened final step uses RK4 instead of applying constant-grid coefficients to unequal spacing. RK45 does not reuse FSAL and accepts only scaled error<=1, not a tiny-step bypass. Local error control is not a certified global error, stability or energy bound. State/control/input references are not retained. Callback effects before a later error/quota failure persist; no partial solution/trace is returned. Builtins:exponential_decay(k=1,dim1),logistic_growth(r=1,K=1,dim1), harmonic_oscillator(omega=1,dim2),van_der_pol(mu=1,dim2), lorenz(sigma=10,rho=28,beta=8/3,dim3).Missing parameters use defaults; finite extras ignored. All supplied parameters finite, logistic K>0, finite omega squared required. Exact state dimension is checked before integration. Default work policies:1000000 attempts,7000000 RHS calls,1000000 retained solution scalar entries; limits overloads allow0 to disable each policy.
      %
      %   r = obj.solve_builtin (system, params, y0, t_start, t_end)
      %
      %   Example:
      %     dm::ode::ODESolver s;std::print("{}\n",s.solve_builtin("exponential_decay",{1.},{1.},0.,.01).function_evaluations); // 4
      %
      %   References:
      %   - NIST DLMF3.7(v), Runge-Kutta Method, https://dlmf.nist.gov/3.7.v.
      %   - J. R. Dormand and P. J. Prince(1980), A family of embedded Runge-Kutta formulae, doi:10.1016/0771-050X(80)90013-3. Native controller does not reuse FSAL and rejects nonconforming tiny trials.
      %
      %   Inputs:
      %     system  char row: Existing builtin identifier, exact spellings above.
      %     params  double vector: Complete finite positional parameters, missing entries defaulted.
      %     y0  double vector: Original finite nonempty fixed-dimensional state.
      %     t_start  double: Original finite initial time.
      %     t_end  double: Original finite strictly later terminal time.
      %
      %   Output:
      %     r  datamunge.ODESolution: Owned actual ODESolution, including both requested endpoint times on success.
      %
      %   Errors:
      %     datamunge:invalid_argument  If complete controls/state/builtin or callback dimension fails. (C++ std::invalid_argument)
      %     datamunge:length_error  If complete/actual count geometry or selected policies fail. (C++ std::length_error)
      %     datamunge:arithmetic_error  If a stage/derivative/proposal or advancing time is not representable. (C++ std::overflow_error)
      %     datamunge:allocation  If owned storage allocation fails. (C++ std::bad_alloc)
      %
      %   C++: ODESolution datamunge::ode::ODESolver::solve_builtin(const std::string & system, const std::vector<double> & params, const std::vector<double> & y0, double t_start, double t_end) const
      %
      %   See also: datamunge.ODEAttempt, datamunge.ODEEvaluation
      r = __datamunge__(1502, obj, system, params, y0, t_start, t_end);
    end
    function r = solve_builtin_with_limits (obj, varargin)
      % solve_builtin_with_limits  Integrate one complete checked forward initial-value problem. Complete finite nonempty y0 and finite forward span t_end>t_start with representable difference are checked before callbacks. Known method, finite positive step/abs_tol, finite rel_tol>=0 and max_step>=0 are validated, including inactive numeric controls. Each callback receives a finite fixed-dimensional stage and must return finite matching dimension; exceptions propagate. Steps must advance representable time; tiny/nonadvancing steps throw rather than loop. No absolute1e-14 endpoint skip; successful output reaches t_end. Adams uses original RK4 startup and clamped order2..4; a shortened final step uses RK4 instead of applying constant-grid coefficients to unequal spacing. RK45 does not reuse FSAL and accepts only scaled error<=1, not a tiny-step bypass. Local error control is not a certified global error, stability or energy bound. State/control/input references are not retained. Callback effects before a later error/quota failure persist; no partial solution/trace is returned. Builtins:exponential_decay(k=1,dim1),logistic_growth(r=1,K=1,dim1), harmonic_oscillator(omega=1,dim2),van_der_pol(mu=1,dim2), lorenz(sigma=10,rho=28,beta=8/3,dim3).Missing parameters use defaults; finite extras ignored. All supplied parameters finite, logistic K>0, finite omega squared required. Exact state dimension is checked before integration. Default work policies:1000000 attempts,7000000 RHS calls,1000000 retained solution scalar entries; limits overloads allow0 to disable each policy.
      %
      %   r = obj.solve_builtin_with_limits (system, params, y0, t_start, t_end)
      %   r = obj.solve_builtin_with_limits (system, params, y0, t_start, t_end, limits)
      %
      %   Example:
      %     dm::ode::ODESolver s;std::print("{}\n",s.solve_builtin_with_limits("exponential_decay",{1.},{1.},0.,.01,{}).size()); // 2
      %
      %   References:
      %   - NIST DLMF3.7(v), Runge-Kutta Method, https://dlmf.nist.gov/3.7.v.
      %   - J. R. Dormand and P. J. Prince(1980), A family of embedded Runge-Kutta formulae, doi:10.1016/0771-050X(80)90013-3. Native controller does not reuse FSAL and rejects nonconforming tiny trials.
      %
      %   Inputs:
      %     system  char row: Existing builtin identifier, exact spellings above.
      %     params  double vector: Complete finite positional parameters, missing entries defaulted.
      %     y0  double vector: Original finite nonempty fixed-dimensional state.
      %     t_start  double: Original finite initial time.
      %     t_end  double: Original finite strictly later terminal time.
      %     limits  datamunge.ODEExecutionLimits, default the C++ default: Actual work/output/history policies, defaults documented above;0 disables each.
      %
      %   Output:
      %     r  datamunge.ODESolution: Owned actual ODESolution, including both requested endpoint times on success.
      %
      %   Errors:
      %     datamunge:invalid_argument  If complete controls/state/builtin or callback dimension fails. (C++ std::invalid_argument)
      %     datamunge:length_error  If complete/actual count geometry or selected policies fail. (C++ std::length_error)
      %     datamunge:arithmetic_error  If a stage/derivative/proposal or advancing time is not representable. (C++ std::overflow_error)
      %     datamunge:allocation  If owned storage allocation fails. (C++ std::bad_alloc)
      %
      %   C++: ODESolution datamunge::ode::ODESolver::solve_builtin_with_limits(const std::string & system, const std::vector<double> & params, const std::vector<double> & y0, double t_start, double t_end, ODEExecutionLimits limits = {}) const
      %
      %   See also: datamunge.ODEAttempt, datamunge.ODEEvaluation
      r = __datamunge__(1503, obj, varargin{:});
    end
    function r = trace_builtin (obj, varargin)
      % trace_builtin  Capture actual canonical forward ODE callback and step histories. Complete finite nonempty y0 and finite forward span t_end>t_start with representable difference are checked before callbacks. Known method, finite positive step/abs_tol, finite rel_tol>=0 and max_step>=0 are validated, including inactive numeric controls. Each callback receives a finite fixed-dimensional stage and must return finite matching dimension; exceptions propagate. Steps must advance representable time; tiny/nonadvancing steps throw rather than loop. No absolute1e-14 endpoint skip; successful output reaches t_end. Adams uses original RK4 startup and clamped order2..4; a shortened final step uses RK4 instead of applying constant-grid coefficients to unequal spacing. RK45 does not reuse FSAL and accepts only scaled error<=1, not a tiny-step bypass. Local error control is not a certified global error, stability or energy bound. State/control/input references are not retained. Callback effects before a later error/quota failure persist; no partial solution/trace is returned. Builtins:exponential_decay(k=1,dim1),logistic_growth(r=1,K=1,dim1), harmonic_oscillator(omega=1,dim2),van_der_pol(mu=1,dim2), lorenz(sigma=10,rho=28,beta=8/3,dim3).Missing parameters use defaults; finite extras ignored. All supplied parameters finite, logistic K>0, finite omega squared required. Exact state dimension is checked before integration. Default work policies:1000000 attempts,7000000 RHS calls,1000000 retained solution scalar entries; limits overloads allow0 to disable each policy. Trace units root8+D(options6,times2,initialD), each accepted solution sample1+D, each callback2+2D, each actual attempt1+2D. Default1000000, 0 disables; admission precedes each retained copy/append. This is not RAM.
      %
      %   r = obj.trace_builtin (system, params, y0, t_start, t_end)
      %   r = obj.trace_builtin (system, params, y0, t_start, t_end, limits)
      %
      %   Example:
      %     dm::ode::ODESolver s;std::print("{}\n",s.trace_builtin("exponential_decay",{1.},{1.},0.,.01).attempts.size()); // 1
      %
      %   References:
      %   - NIST DLMF3.7(v), Runge-Kutta Method, https://dlmf.nist.gov/3.7.v.
      %   - J. R. Dormand and P. J. Prince(1980), A family of embedded Runge-Kutta formulae, doi:10.1016/0771-050X(80)90013-3. Native controller does not reuse FSAL and rejects nonconforming tiny trials.
      %
      %   Inputs:
      %     system  char row: Existing builtin identifier, exact spellings above.
      %     params  double vector: Complete finite positional parameters, missing entries defaulted.
      %     y0  double vector: Original finite nonempty fixed-dimensional state.
      %     t_start  double: Original finite initial time.
      %     t_end  double: Original finite strictly later terminal time.
      %     limits  datamunge.ODEExecutionLimits, default the C++ default: Actual work/output/history policies, defaults documented above;0 disables each.
      %
      %   Output:
      %     r  datamunge.ODETrace: Owned actual ODETrace, including both requested endpoint times on success.
      %
      %   Errors:
      %     datamunge:invalid_argument  If complete controls/state/builtin or callback dimension fails. (C++ std::invalid_argument)
      %     datamunge:length_error  If complete/actual count geometry or selected policies fail. (C++ std::length_error)
      %     datamunge:arithmetic_error  If a stage/derivative/proposal or advancing time is not representable. (C++ std::overflow_error)
      %     datamunge:allocation  If owned storage allocation fails. (C++ std::bad_alloc)
      %
      %   C++: ODETrace datamunge::ode::ODESolver::trace_builtin(const std::string & system, const std::vector<double> & params, const std::vector<double> & y0, double t_start, double t_end, ODEExecutionLimits limits = {}) const
      %
      %   See also: datamunge.ODEAttempt, datamunge.ODEEvaluation
      r = __datamunge__(1504, obj, varargin{:});
    end
    function r = options (obj)
      % options  Borrow the owned validated numerical options without mutation.
      %
      %   r = obj.options ()
      %
      %   Example:
      %     dm::ode::ODESolver s;std::print("{}\n",s.options().multistep_order); // 4
      %
      %   Output:
      %     r  datamunge.ODEOptions: Read-only reference valid until this solver is destroyed.
      %
      %   C++: const ODEOptions & datamunge::ode::ODESolver::options() const
      %
      %   See also: datamunge.ODEOptions
      r = __datamunge__(1505, obj);
    end
  end
end
% Generated by Rosetta from datamungeoctave/rosetta/bindings.hpp: class datamunge::ode::ODESolver. Do not edit.

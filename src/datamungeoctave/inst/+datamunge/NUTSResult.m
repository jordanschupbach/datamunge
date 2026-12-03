classdef NUTSResult < datamunge.NativeObject
  % NUTSResult  Output of NUTS::sample().
  %
  %   obj = datamunge.NUTSResult ()
  %
  %   Properties:
  %     samples  double matrix (rows): Post-warmup draws, one vector<double> per sample.
  %     accept_rate  double: Mean Metropolis acceptance statistic across all iterations (the same quantity the step-size adaptation targets).
  %     final_step_size  double: Step size used after warmup.
  %     num_divergences  integer: Number of iterations, warmup included, whose trajectory diverged.
  %     divergent  integer vector: Per post-warmup draw: 1 if that iteration's trajectory diverged, else 0.
  %     tree_depth  integer vector: Per post-warmup draw: number of trajectory doublings performed (tree depth).
  %     n_leapfrog  integer vector: Per post-warmup draw: number of leapfrog steps (gradient evaluations) used.
  %     energy  double vector: Per post-warmup draw: the Hamiltonian
  %     accept_stat  double vector: Per post-warmup draw: the acceptance statistic (mean Metropolis acceptance probability over the trajectory's leaves), the quantity step-size adaptation targets.
  %     warmup_samples  double matrix (rows): Warmup draws, one per warmup iteration (for trace plots with warmup shown).
  %     warmup_step_size  double vector: Step size used in each warmup iteration (the dual-averaging path).
  %     warmup_accept_stat  double vector: Acceptance statistic of each warmup iteration.
  %     warmup_tree_depth  integer vector: Tree depth of each warmup iteration.
  %
  %   C++: class datamunge::bayes::NUTSResult
  properties (Dependent)
    samples  % Post-warmup draws, one vector<double> per sample.
    accept_rate  % Mean Metropolis acceptance statistic across all iterations (the same quantity the step-size adaptation targets).
    final_step_size  % Step size used after warmup.
    num_divergences  % Number of iterations, warmup included, whose trajectory diverged.
    divergent  % Per post-warmup draw: 1 if that iteration's trajectory diverged, else 0.
    tree_depth  % Per post-warmup draw: number of trajectory doublings performed (tree depth).
    n_leapfrog  % Per post-warmup draw: number of leapfrog steps (gradient evaluations) used.
    energy  % Per post-warmup draw: the Hamiltonian
    accept_stat  % Per post-warmup draw: the acceptance statistic (mean Metropolis acceptance probability over the trajectory's leaves), the quantity step-size adaptation targets.
    warmup_samples  % Warmup draws, one per warmup iteration (for trace plots with warmup shown).
    warmup_step_size  % Step size used in each warmup iteration (the dual-averaging path).
    warmup_accept_stat  % Acceptance statistic of each warmup iteration.
    warmup_tree_depth  % Tree depth of each warmup iteration.
  end
  methods
    function obj = NUTSResult (varargin)
      % NUTSResult  Construct a C++ datamunge::bayes::NUTSResult.
      %
      %   obj = datamunge.NUTSResult ()
      %
      %   C++: datamunge::bayes::NUTSResult::NUTSResult()
      obj@datamunge.NativeObject(struct('rosetta_skip__', true));
      if nargin == 1 && isstruct (varargin{1}) && isfield (varargin{1}, 'rosetta_skip__')
        return;
      end
      __datamunge__(-2, obj, 442, false, varargin{:});
    end
    function v = get.samples (obj)
      v = __datamunge__(416, obj);
    end
    function set.samples (obj, v)
      __datamunge__(417, obj, v);
    end
    function v = get.accept_rate (obj)
      v = __datamunge__(418, obj);
    end
    function set.accept_rate (obj, v)
      __datamunge__(419, obj, v);
    end
    function v = get.final_step_size (obj)
      v = __datamunge__(420, obj);
    end
    function set.final_step_size (obj, v)
      __datamunge__(421, obj, v);
    end
    function v = get.num_divergences (obj)
      v = __datamunge__(422, obj);
    end
    function set.num_divergences (obj, v)
      __datamunge__(423, obj, v);
    end
    function v = get.divergent (obj)
      v = __datamunge__(424, obj);
    end
    function set.divergent (obj, v)
      __datamunge__(425, obj, v);
    end
    function v = get.tree_depth (obj)
      v = __datamunge__(426, obj);
    end
    function set.tree_depth (obj, v)
      __datamunge__(427, obj, v);
    end
    function v = get.n_leapfrog (obj)
      v = __datamunge__(428, obj);
    end
    function set.n_leapfrog (obj, v)
      __datamunge__(429, obj, v);
    end
    function v = get.energy (obj)
      v = __datamunge__(430, obj);
    end
    function set.energy (obj, v)
      __datamunge__(431, obj, v);
    end
    function v = get.accept_stat (obj)
      v = __datamunge__(432, obj);
    end
    function set.accept_stat (obj, v)
      __datamunge__(433, obj, v);
    end
    function v = get.warmup_samples (obj)
      v = __datamunge__(434, obj);
    end
    function set.warmup_samples (obj, v)
      __datamunge__(435, obj, v);
    end
    function v = get.warmup_step_size (obj)
      v = __datamunge__(436, obj);
    end
    function set.warmup_step_size (obj, v)
      __datamunge__(437, obj, v);
    end
    function v = get.warmup_accept_stat (obj)
      v = __datamunge__(438, obj);
    end
    function set.warmup_accept_stat (obj, v)
      __datamunge__(439, obj, v);
    end
    function v = get.warmup_tree_depth (obj)
      v = __datamunge__(440, obj);
    end
    function set.warmup_tree_depth (obj, v)
      __datamunge__(441, obj, v);
    end
  end
end
% Generated by Rosetta from datamungeoctave/rosetta/bindings.hpp: class datamunge::bayes::NUTSResult. Do not edit.

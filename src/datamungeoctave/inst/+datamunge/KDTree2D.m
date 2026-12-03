classdef KDTree2D < datamunge.NativeObject
  % KDTree2D  Own a balanced alternating-axis median tree for planar nearest/k/radius queries. Finite points required. Stable deterministic build ties use other coordinate, then original input index; each node retains original identity. Nearest and k-nearest equal computed distances prefer earliest input index, including duplicates. Distances use widened coordinate subtraction and hypot, avoiding the old double square overflow/underflow; they remain rounded machine values. Construction expected O(n log(n+1)) work/O(n) owned storage; tree height O(log n). Queries can visit every node: no universal average O(log n) guarantee without distribution assumptions. No insertion/removal. Const queries use local state and share no mutable state; original caller data are not retained.
  %
  %   obj = datamunge.KDTree2D (points)
  %   obj = datamunge.KDTree2D (points, max_points)
  %
  %   Example:
  %     const dm::geometry::KDTree2D tree({{0,0},{3,4}});
  %     std::print("{}\n",tree.nearest({1,0}).x); // 0
  %
  %   References:
  %   - Bentley(1975), Multidimensional binary search trees used for associative searching, https://doi.org/10.1145/361002.361007.
  %
  %   Methods:
  %     empty  Report whether the original point set is empty.
  %     size_  Count stored points, including distinct identities at equal coordinates.
  %     nearest  Return a nearest stored point under widened rounded hypot distance. Equal computed distances prefer the earliest original input. O(n) worst visited work/O(log n) recursion storage; no allocation/history/input copying.
  %     k_nearest  Return up to k closest coordinates, ordered by widened distance then original id. Duplicate coordinates retain multiplicity. k=0/empty returns empty after finite query validation. O(n log(min(k,n)+1)) worst work, O(k+log n) working storage.
  %     points_in_radius  Return all stored coordinates with widened distance<=radius, in tree traversal order. Inclusive boundary, duplicate multiplicity. Negative/NaN radius rejects; positive infinity includes every point without requiring a finite norm. O(n) worst work, O(log n) recursion plus O(results) owned output.
  %     nearest_trace  Own the original cloud and record actual nearest traversal operations once. Same answer/arithmetic/ties as nearest(). Complete point copies add O(n); each point/plane record is admitted before its distance/decision. Default million-record cap, zero off; excludes vector capacity/byte/RAM overhead. Failed call exposes no partial trace and never mutates the tree.
  %
  %   C++: class datamunge::geometry::KDTree2D
  %
  %   See also: datamunge.nearest_trace(), datamunge.k_nearest(), datamunge.points_in_radius()
  methods
    function obj = KDTree2D (varargin)
      % KDTree2D  Construct a C++ datamunge::geometry::KDTree2D.
      %
      %   obj = datamunge.KDTree2D (points)
      %   obj = datamunge.KDTree2D (points, max_points)
      %
      %   Example:
      %     std::print("{}\n",dm::geometry::KDTree2D({{0,0}},1).size()); // 1
      %
      %   Validate/admit points and build the owned balanced median tree. The legacy by-value parameter copy occurs before validation; finite/input admission precedes internal indexed-record/node allocation. Complete point cap counts records, excluding call-boundary copy/capacity/byte/RAM overhead.
      %
      %   Inputs:
      %     points  cell array of datamunge.Point2D: Owned value argument, possibly empty; duplicates allowed.
      %     max_points  integer, default 1000000: Complete optional point ceiling, default million, zero off.
      %
      %   Errors:
      %     datamunge:invalid_argument  On a nonfinite coordinate. (C++ std::invalid_argument)
      %     datamunge:length_error  On signed-length/container/optional point limits. (C++ std::length_error)
      %     datamunge:allocation  On allocation failure. (C++ std::bad_alloc)
      %
      %   C++: datamunge::geometry::KDTree2D::KDTree2D(std::vector<Point2D> points, std::size_t max_points = 1000000)
      obj@datamunge.NativeObject(struct('rosetta_skip__', true));
      if nargin == 1 && isstruct (varargin{1}) && isfield (varargin{1}, 'rosetta_skip__')
        return;
      end
      __datamunge__(-2, obj, 1261, false, varargin{:});
    end
    function r = empty (obj)
      % empty  Report whether the original point set is empty.
      %
      %   r = obj.empty ()
      %
      %   Output:
      %     r  logical: True exactly for zero stored points.
      %
      %   C++: bool datamunge::geometry::KDTree2D::empty() const
      r = __datamunge__(1255, obj);
    end
    function r = size_ (obj)
      % size_  Count stored points, including distinct identities at equal coordinates.
      %
      %   r = obj.size_ ()
      %
      %   Output:
      %     r  integer: Original owned point count.
      %
      %   C++: std::size_t datamunge::geometry::KDTree2D::size() const
      r = __datamunge__(1256, obj);
    end
    function r = nearest (obj, query)
      % nearest  Return a nearest stored point under widened rounded hypot distance. Equal computed distances prefer the earliest original input. O(n) worst visited work/O(log n) recursion storage; no allocation/history/input copying.
      %
      %   r = obj.nearest (query)
      %
      %   Example:
      %     std::print("{}\n",dm::geometry::KDTree2D({{0,0},{2,0}}).nearest({1,0}).x); // 0
      %
      %   Inputs:
      %     query  datamunge.Point2D: Borrowed finite query, unchanged.
      %
      %   Output:
      %     r  datamunge.Point2D: Owned selected original coordinate, not a reference.
      %
      %   Errors:
      %     datamunge:invalid_argument  On nonfinite query, even for an empty tree. (C++ std::invalid_argument)
      %     datamunge:native  On empty tree. (C++ std::logic_error)
      %     datamunge:arithmetic_error  If widened distance is nonfinite on this platform. (C++ std::overflow_error)
      %
      %   C++: Point2D datamunge::geometry::KDTree2D::nearest(const Point2D & query) const
      %
      %   See also: datamunge.nearest_trace()
      r = __datamunge__(1257, obj, query);
    end
    function r = k_nearest (obj, query, k)
      % k_nearest  Return up to k closest coordinates, ordered by widened distance then original id. Duplicate coordinates retain multiplicity. k=0/empty returns empty after finite query validation. O(n log(min(k,n)+1)) worst work, O(k+log n) working storage.
      %
      %   r = obj.k_nearest (query, k)
      %
      %   Example:
      %     std::print("{}\n",dm::geometry::KDTree2D({{0,0},{2,0}}).k_nearest({1,0},5).size()); // 2
      %
      %   Inputs:
      %     query  datamunge.Point2D: Borrowed finite query.
      %     k  integer: Requested result count, clamped to tree size before heap use.
      %
      %   Output:
      %     r  cell array of datamunge.Point2D: Owned nearest-first coordinates, possibly fewer than k.
      %
      %   Errors:
      %     datamunge:invalid_argument  On nonfinite query. (C++ std::invalid_argument)
      %     datamunge:arithmetic_error  On nonfinite widened distance. (C++ std::overflow_error)
      %     datamunge:allocation  On heap/result allocation failure. (C++ std::bad_alloc)
      %
      %   C++: std::vector<Point2D> datamunge::geometry::KDTree2D::k_nearest(const Point2D & query, std::size_t k) const
      %
      %   See also: datamunge.nearest(), datamunge.points_in_radius()
      r = __datamunge__(1258, obj, query, k);
    end
    function r = points_in_radius (obj, query, radius)
      % points_in_radius  Return all stored coordinates with widened distance<=radius, in tree traversal order. Inclusive boundary, duplicate multiplicity. Negative/NaN radius rejects; positive infinity includes every point without requiring a finite norm. O(n) worst work, O(log n) recursion plus O(results) owned output.
      %
      %   r = obj.points_in_radius (query, radius)
      %
      %   Example:
      %     std::print("{}\n",dm::geometry::KDTree2D({{0,0},{2,0}}).points_in_radius({1,0},1).size()); // 2
      %
      %   Inputs:
      %     query  datamunge.Point2D: Borrowed finite query, validated even for empty tree.
      %     radius  double: Nonnegative radius in coordinate units, positive infinity allowed.
      %
      %   Output:
      %     r  cell array of datamunge.Point2D: Owned matching coordinates, no guaranteed distance sorting.
      %
      %   Errors:
      %     datamunge:invalid_argument  On nonfinite query or negative/NaN radius. (C++ std::invalid_argument)
      %     datamunge:arithmetic_error  On nonfinite widened distance for a finite-radius query. (C++ std::overflow_error)
      %     datamunge:allocation  On result allocation failure. (C++ std::bad_alloc)
      %
      %   C++: std::vector<Point2D> datamunge::geometry::KDTree2D::points_in_radius(const Point2D & query, double radius) const
      %
      %   See also: datamunge.k_nearest()
      r = __datamunge__(1259, obj, query, radius);
    end
    function r = nearest_trace (obj, varargin)
      % nearest_trace  Own the original cloud and record actual nearest traversal operations once. Same answer/arithmetic/ties as nearest(). Complete point copies add O(n); each point/plane record is admitted before its distance/decision. Default million-record cap, zero off; excludes vector capacity/byte/RAM overhead. Failed call exposes no partial trace and never mutates the tree.
      %
      %   r = obj.nearest_trace (query)
      %   r = obj.nearest_trace (query, max_entries)
      %
      %   Example:
      %     std::print("{}\n",dm::geometry::KDTree2D({{0,0}}).nearest_trace({1,0}).work.visited_nodes); // 1
      %
      %   Inputs:
      %     query  datamunge.Point2D: Borrowed finite query.
      %     max_entries  integer, default 1000000: Actual point/plane record ceiling, default million, zero off.
      %
      %   Output:
      %     r  datamunge.KDNearestTrace: Owned original cloud, actual nearest answer/work/chronology.
      %
      %   Errors:
      %     datamunge:invalid_argument  On nonfinite query. (C++ std::invalid_argument)
      %     datamunge:native  On empty tree. (C++ std::logic_error)
      %     datamunge:length_error  On enabled history ceiling/container/work overflow. (C++ std::length_error)
      %     datamunge:arithmetic_error  On nonfinite widened distance. (C++ std::overflow_error)
      %     datamunge:allocation  On capture allocation failure. (C++ std::bad_alloc)
      %
      %   C++: KDNearestTrace datamunge::geometry::KDTree2D::nearest_trace(const Point2D & query, std::size_t max_entries = 1000000) const
      %
      %   See also: datamunge.KDNearestProbe
      r = __datamunge__(1260, obj, varargin{:});
    end
  end
end
% Generated by Rosetta from datamungeoctave/rosetta/bindings.hpp: class datamunge::geometry::KDTree2D. Do not edit.

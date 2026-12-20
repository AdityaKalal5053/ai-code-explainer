"""Generate `data/code_patterns.csv` with curated algorithms, patterns, data structures, and anti-patterns."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR  # noqa: E402

PATTERNS: list[dict[str, str]] = [
    # --- Algorithms (Python & multi-language) ---
    {
        "pattern_id": "ALG01", "name": "Binary Search (Iterative)", "category": "Searching",
        "kind": "algorithm", "language": "Python",
        "description": "Divides a sorted array in half each iteration to locate a target in O(log n).",
        "advice": "Ensure the input list is sorted before searching; use mid = left + (right - left) // 2.",
        "code": "def binary_search(nums, target):\n    left, right = 0, len(nums) - 1\n    while left <= right:\n        mid = left + (right - left) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1",
    },
    {
        "pattern_id": "ALG02", "name": "Binary Search (Java)", "category": "Searching",
        "kind": "algorithm", "language": "Java",
        "description": "Logarithmic iterative binary search over a sorted int array in Java.",
        "advice": "Prevent integer overflow when computing mid via low + (high - low) / 2.",
        "code": "public static int binarySearch(int[] arr, int target) {\n    int low = 0, high = arr.length - 1;\n    while (low <= high) {\n        int mid = low + (high - low) / 2;\n        if (arr[mid] == target) return mid;\n        if (arr[mid] < target) low = mid + 1;\n        else high = mid - 1;\n    }\n    return -1;\n}",
    },
    {
        "pattern_id": "ALG03", "name": "Binary Search (Go)", "category": "Searching",
        "kind": "algorithm", "language": "Go",
        "description": "Iterative binary search over a Go slice returning index or -1.",
        "advice": "Prefer Go's standard slices.BinarySearch in production unless custom logic is required.",
        "code": "func BinarySearch(nums []int, target int) int {\n    low, high := 0, len(nums)-1\n    for low <= high {\n        mid := low + (high-low)/2\n        if nums[mid] == target { return mid }\n        if nums[mid] < target { low = mid + 1 } else { high = mid - 1 }\n    }\n    return -1\n}",
    },
    {
        "pattern_id": "ALG04", "name": "Merge Sort (Divide & Conquer)", "category": "Sorting",
        "kind": "algorithm", "language": "Python",
        "description": "Stable O(n log n) recursive divide-and-conquer sorting algorithm.",
        "advice": "Good for guaranteed worst-case O(n log n), though Python's built-in Timsort is faster in practice.",
        "code": "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    out = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i]); i += 1\n        else:\n            out.append(right[j]); j += 1\n    return out + left[i:] + right[j:]",
    },
    {
        "pattern_id": "ALG05", "name": "Quicksort (In-Place C++)", "category": "Sorting",
        "kind": "algorithm", "language": "C++",
        "description": "In-place recursive Lomuto partition quicksort over std::vector.",
        "advice": "Choose randomized or median-of-three pivots to avoid O(n^2) worst case on sorted input.",
        "code": "int partition(std::vector<int>& a, int lo, int hi) {\n    int pivot = a[hi], i = lo - 1;\n    for (int j = lo; j < hi; ++j)\n        if (a[j] <= pivot) std::swap(a[++i], a[j]);\n    std::swap(a[i + 1], a[hi]);\n    return i + 1;\n}\nvoid quickSort(std::vector<int>& a, int lo, int hi) {\n    if (lo < hi) { int p = partition(a, lo, hi); quickSort(a, lo, p - 1); quickSort(a, p + 1, hi); }\n}",
    },
    {
        "pattern_id": "ALG06", "name": "Bubble Sort (Quadratic C)", "category": "Sorting",
        "kind": "algorithm", "language": "C",
        "description": "Simple nested-loop comparison sort with O(n^2) time complexity.",
        "advice": "Fine for teaching; replace with qsort, merge sort, or Timsort for larger datasets.",
        "code": "void bubble_sort(int arr[], int n) {\n    for (int i = 0; i < n - 1; i++) {\n        for (int j = 0; j < n - i - 1; j++) {\n            if (arr[j] > arr[j + 1]) {\n                int t = arr[j]; arr[j] = arr[j + 1]; arr[j + 1] = t;\n            }\n        }\n    }\n}",
    },
    {
        "pattern_id": "ALG07", "name": "Breadth-First Search (BFS)", "category": "Graph",
        "kind": "algorithm", "language": "Python",
        "description": "Queue-based graph traversal guaranteeing shortest path in unweighted graphs.",
        "advice": "Always track visited nodes on enqueue to prevent duplicate work or infinite loops.",
        "code": "from collections import deque\ndef bfs(graph, start, goal):\n    q = deque([[start]])\n    seen = {start}\n    while q:\n        path = q.popleft()\n        if path[-1] == goal:\n            return path\n        for nxt in graph.get(path[-1], []):\n            if nxt not in seen:\n                seen.add(nxt)\n                q.append(path + [nxt])\n    return []",
    },
    {
        "pattern_id": "ALG08", "name": "Breadth-First Search (C++)", "category": "Graph",
        "kind": "algorithm", "language": "C++",
        "description": "Adjacency-list BFS returning traversal order using std::queue.",
        "advice": "Use reserve() on output vectors for large graphs.",
        "code": "std::vector<int> bfs(const std::vector<std::vector<int>>& adj, int s) {\n    std::vector<bool> vis(adj.size(), false);\n    std::queue<int> q; std::vector<int> order;\n    vis[s] = true; q.push(s);\n    while (!q.empty()) {\n        int u = q.front(); q.pop(); order.push_back(u);\n        for (int v : adj[u]) if (!vis[v]) { vis[v] = true; q.push(v); }\n    }\n    return order;\n}",
    },
    {
        "pattern_id": "ALG09", "name": "Depth-First Search (DFS)", "category": "Graph",
        "kind": "algorithm", "language": "Python",
        "description": "Recursive graph/tree exploration visiting branches deeply before backtracking.",
        "advice": "Watch Python's recursion limit (~1000) on very deep graphs; use an explicit stack if needed.",
        "code": "def dfs(graph, node, visited=None):\n    if visited is None:\n        visited = set()\n    visited.add(node)\n    for nxt in graph.get(node, []):\n        if nxt not in visited:\n            dfs(graph, nxt, visited)\n    return visited",
    },
    {
        "pattern_id": "ALG10", "name": "Memoized Fibonacci (DP)", "category": "Dynamic Programming",
        "kind": "algorithm", "language": "Python",
        "description": "Top-down dynamic programming using lru_cache to reduce Fibonacci to O(n).",
        "advice": "For very large n, prefer bottom-up iteration to avoid stack overflow and save memory.",
        "code": "from functools import lru_cache\n@lru_cache(maxsize=None)\ndef fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)",
    },
    {
        "pattern_id": "ALG11", "name": "Bottom-Up Dynamic Programming", "category": "Dynamic Programming",
        "kind": "algorithm", "language": "C++",
        "description": "Iterative DP table avoiding recursive call overhead (climbing stairs / Fibonacci).",
        "advice": "Can be space-optimized to O(1) by keeping only the last two states.",
        "code": "int climbStairs(int n) {\n    if (n <= 2) return n;\n    std::vector<int> dp(n + 1, 0);\n    dp[1] = 1; dp[2] = 2;\n    for (int i = 3; i <= n; ++i) dp[i] = dp[i - 1] + dp[i - 2];\n    return dp[n];\n}",
    },
    {
        "pattern_id": "ALG12", "name": "Kadane's Max Subarray", "category": "Dynamic Programming",
        "kind": "algorithm", "language": "C++",
        "description": "Single-pass O(n) algorithm finding the contiguous subarray with maximum sum.",
        "advice": "Handle empty inputs explicitly before indexing element 0.",
        "code": "int maxSubArray(const std::vector<int>& nums) {\n    int best = nums[0], cur = nums[0];\n    for (size_t i = 1; i < nums.size(); ++i) {\n        cur = std::max(nums[i], cur + nums[i]);\n        best = std::max(best, cur);\n    }\n    return best;\n}",
    },
    {
        "pattern_id": "ALG13", "name": "Two Sum Hash Map Lookup", "category": "Hashing",
        "kind": "algorithm", "language": "Java",
        "description": "Uses a HashMap to turn an O(n^2) pair search into O(n) time.",
        "advice": "Check whether duplicate values are allowed before overwriting map entries.",
        "code": "public int[] twoSum(int[] nums, int target) {\n    Map<Integer, Integer> seen = new HashMap<>();\n    for (int i = 0; i < nums.length; i++) {\n        int need = target - nums[i];\n        if (seen.containsKey(need)) return new int[]{seen.get(need), i};\n        seen.put(nums[i], i);\n    }\n    return new int[]{};\n}",
    },
    {
        "pattern_id": "ALG14", "name": "Two Pointers Palindrome Check", "category": "Strings",
        "kind": "algorithm", "language": "JavaScript",
        "description": "Compares characters inward from both ends in O(n) time and O(1) extra index pointers.",
        "advice": "Normalize casing and strip punctuation consistently before comparing.",
        "code": "function isPalindrome(s) {\n  const clean = s.toLowerCase().replace(/[^a-z0-9]/g, '');\n  let l = 0, r = clean.length - 1;\n  while (l < r) {\n    if (clean[l] !== clean[r]) return false;\n    l++; r--;\n  }\n  return true;\n}",
    },
    {
        "pattern_id": "ALG15", "name": "Euclidean GCD", "category": "Math",
        "kind": "algorithm", "language": "C",
        "description": "Computes greatest common divisor in O(log min(a, b)) time.",
        "advice": "Take absolute values if negative integers may be passed.",
        "code": "int gcd(int a, int b) {\n    while (b != 0) {\n        int r = a % b;\n        a = b;\n        b = r;\n    }\n    return a;\n}",
    },
    {
        "pattern_id": "ALG16", "name": "Frequency Counter Pattern", "category": "Hashing",
        "kind": "algorithm", "language": "Python",
        "description": "Counts element or word frequencies cleanly using collections.Counter.",
        "advice": "Normalize case and filter stop words early for NLP tasks.",
        "code": "from collections import Counter\nimport re\ndef word_counts(text, k=5):\n    words = re.findall(r'[a-z]+', text.lower())\n    return Counter(words).most_common(k)",
    },
    {
        "pattern_id": "ALG17", "name": "Anagram Grouping", "category": "Hashing",
        "kind": "algorithm", "language": "Python",
        "description": "Groups strings sharing canonical sorted-character keys.",
        "advice": "For long strings over a fixed alphabet, a 26-count tuple key avoids sorting overhead.",
        "code": "def group_anagrams(words):\n    groups = {}\n    for w in words:\n        key = ''.join(sorted(w.lower()))\n        groups.setdefault(key, []).append(w)\n    return list(groups.values())",
    },
    {
        "pattern_id": "ALG18", "name": "Prime Trial Division", "category": "Math",
        "kind": "algorithm", "language": "Java",
        "description": "Checks primality by testing divisors up to sqrt(n).",
        "advice": "For many queries up to N, use the Sieve of Eratosthenes instead.",
        "code": "public boolean isPrime(int n) {\n    if (n <= 1) return false;\n    for (int d = 2; d * d <= n; d++)\n        if (n % d == 0) return false;\n    return true;\n}",
    },
    # --- Data Structures ---
    {
        "pattern_id": "DS01", "name": "LRU Cache (OrderedDict)", "category": "Caching",
        "kind": "data_structure", "language": "Python",
        "description": "O(1) get/put cache evicting the least recently used entry.",
        "advice": "Always validate capacity > 0 before storing entries.",
        "code": "from collections import OrderedDict\nclass LRUCache:\n    def __init__(self, capacity):\n        self.cap = capacity\n        self.od = OrderedDict()\n    def get(self, k):\n        if k not in self.od: return -1\n        self.od.move_to_end(k)\n        return self.od[k]\n    def put(self, k, v):\n        self.od[k] = v\n        self.od.move_to_end(k)\n        if len(self.od) > self.cap: self.od.popitem(last=False)",
    },
    {
        "pattern_id": "DS02", "name": "Balanced Bracket Stack", "category": "Stack",
        "kind": "data_structure", "language": "Java",
        "description": "Uses a LIFO stack (ArrayDeque) to validate matched parentheses/brackets.",
        "advice": "Prefer ArrayDeque over legacy synchronized java.util.Stack.",
        "code": "Deque<Character> st = new ArrayDeque<>();\nfor (char ch : expr.toCharArray()) {\n    if (ch == '(' || ch == '[') st.push(ch);\n    else if (ch == ')' || ch == ']') {\n        if (st.isEmpty()) return false;\n        st.pop();\n    }\n}\nreturn st.isEmpty();",
    },
    {
        "pattern_id": "DS03", "name": "Singly Linked List Node (C)", "category": "Linked List",
        "kind": "data_structure", "language": "C",
        "description": "Manual heap allocation and head insertion for a C linked list.",
        "advice": "Always check malloc() return value and free all nodes on teardown.",
        "code": "typedef struct Node { int val; struct Node* next; } Node;\nNode* push_front(Node* head, int v) {\n    Node* n = malloc(sizeof(Node));\n    if (!n) return head;\n    n->val = v; n->next = head;\n    return n;\n}",
    },
    {
        "pattern_id": "DS04", "name": "RAII Smart Pointer List (C++)", "category": "Memory Management",
        "kind": "data_structure", "language": "C++",
        "description": "Uses std::unique_ptr to guarantee leak-free ownership of linked nodes.",
        "advice": "Prefer smart pointers over raw new/delete in modern C++.",
        "code": "struct Node {\n    int value;\n    std::unique_ptr<Node> next;\n    explicit Node(int v) : value(v), next(nullptr) {}\n};",
    },
    {
        "pattern_id": "DS05", "name": "Generic Typed Stack", "category": "Stack",
        "kind": "data_structure", "language": "TypeScript",
        "description": "Generic LIFO stack preserving strict element typing.",
        "advice": "Return T | undefined from pop/peek to surface empty-stack handling at compile time.",
        "code": "export class Stack<T> {\n  private items: T[] = [];\n  push(item: T): void { this.items.push(item); }\n  pop(): T | undefined { return this.items.pop(); }\n  peek(): T | undefined { return this.items[this.items.length - 1]; }\n}",
    },
    # --- Design Patterns & Idioms ---
    {
        "pattern_id": "PAT01", "name": "Debounce Closure", "category": "UI / Async",
        "kind": "pattern", "language": "JavaScript",
        "description": "Delays invoking a callback until calls stop arriving for wait ms.",
        "advice": "Essential for search inputs and resize handlers to cut unnecessary API calls.",
        "code": "function debounce(fn, wait) {\n  let timer = null;\n  return function (...args) {\n    clearTimeout(timer);\n    timer = setTimeout(() => fn.apply(this, args), wait);\n  };\n}",
    },
    {
        "pattern_id": "PAT02", "name": "Throttle Utility", "category": "UI / Async",
        "kind": "pattern", "language": "JavaScript",
        "description": "Ensures a callback executes at most once within each limitMs window.",
        "advice": "Ideal for scroll/mousemove events where steady updates matter.",
        "code": "function throttle(fn, limitMs) {\n  let last = 0;\n  return (...args) => {\n    const now = Date.now();\n    if (now - last >= limitMs) { last = now; return fn(...args); }\n  };\n}",
    },
    {
        "pattern_id": "PAT03", "name": "Event Emitter (Pub-Sub)", "category": "Architecture",
        "kind": "pattern", "language": "JavaScript",
        "description": "Decouples publishers from subscribers via a Map of event listeners.",
        "advice": "Add an off()/unsubscribe method in long-lived apps to prevent memory leaks.",
        "code": "class EventEmitter {\n  constructor() { this.map = new Map(); }\n  on(evt, cb) { this.map.set(evt, [...(this.map.get(evt) || []), cb]); }\n  emit(evt, data) { (this.map.get(evt) || []).forEach(cb => cb(data)); }\n}",
    },
    {
        "pattern_id": "PAT04", "name": "Memoization Decorator/Wrapper", "category": "Caching",
        "kind": "pattern", "language": "JavaScript",
        "description": "Caches pure function outputs keyed by serialized arguments.",
        "advice": "Only memoize pure functions and bound cache size to avoid unbounded memory growth.",
        "code": "function memoize(fn) {\n  const cache = new Map();\n  return (...args) => {\n    const k = JSON.stringify(args);\n    if (cache.has(k)) return cache.get(k);\n    const v = fn(...args); cache.set(k, v); return v;\n  };\n}",
    },
    {
        "pattern_id": "PAT05", "name": "Builder Pattern", "category": "OOP",
        "kind": "pattern", "language": "Java",
        "description": "Constructs immutable configuration objects step-by-step via fluent setters.",
        "advice": "Great when a constructor would otherwise require many optional parameters.",
        "code": "public static class Builder {\n    private String host = \"localhost\";\n    private int timeout = 3000;\n    public Builder host(String h) { this.host = h; return this; }\n    public Builder timeout(int t) { this.timeout = t; return this; }\n    public Config build() { return new Config(this); }\n}",
    },
    {
        "pattern_id": "PAT06", "name": "Double-Checked Locking Singleton", "category": "Concurrency",
        "kind": "pattern", "language": "Java",
        "description": "Lazy thread-safe singleton using volatile and synchronized block.",
        "advice": "Often simpler in Java to use an enum singleton or dependency injection.",
        "code": "public static Logger getInstance() {\n    if (instance == null) {\n        synchronized (Logger.class) {\n            if (instance == null) instance = new Logger();\n        }\n    }\n    return instance;\n}",
    },
    {
        "pattern_id": "PAT07", "name": "Exponential Backoff Retry", "category": "Resilience",
        "kind": "pattern", "language": "Python",
        "description": "Retries transient failures with exponentially increasing wait times.",
        "advice": "Add jitter and retry only idempotent/transient errors (e.g. 429/503).",
        "code": "import time\ndef retry(fn, attempts=3, base_delay=0.5):\n    for i in range(attempts):\n        try:\n            return fn()\n        except RuntimeError:\n            if i == attempts - 1: raise\n            time.sleep(base_delay * (2 ** i))",
    },
    {
        "pattern_id": "PAT08", "name": "Context Manager File I/O", "category": "I/O Safety",
        "kind": "pattern", "language": "Python",
        "description": "Safely opens, reads, and automatically closes files using 'with'.",
        "advice": "Specify encoding='utf-8' explicitly for cross-platform reliability on Windows.",
        "code": "from pathlib import Path\ndef read_text_safe(path):\n    with Path(path).open('r', encoding='utf-8') as f:\n        return f.read()",
    },
    {
        "pattern_id": "PAT09", "name": "Go JSON HTTP Handler", "category": "Web API",
        "kind": "pattern", "language": "Go",
        "description": "Standard net/http handler encoding a typed struct as JSON.",
        "advice": "Always set Content-Type header before writing body and check Encode errors.",
        "code": "func healthHandler(w http.ResponseWriter, r *http.Request) {\n    w.Header().Set(\"Content-Type\", \"application/json\")\n    _ = json.NewEncoder(w).Encode(map[string]string{\"status\": \"ok\"})\n}",
    },
    {
        "pattern_id": "PAT10", "name": "Go Mutex-Protected Counter", "category": "Concurrency",
        "kind": "pattern", "language": "Go",
        "description": "Guards shared mutable state with sync.Mutex and defer Unlock.",
        "advice": "Use defer c.mu.Unlock() right after Lock() to prevent deadlocks on early returns.",
        "code": "type Counter struct { mu sync.Mutex; val int }\nfunc (c *Counter) Inc() {\n    c.mu.Lock()\n    defer c.mu.Unlock()\n    c.val++\n}",
    },
    {
        "pattern_id": "PAT11", "name": "Go Worker Channel", "category": "Concurrency",
        "kind": "pattern", "language": "Go",
        "description": "Processes jobs from a receive-only channel and emits results.",
        "advice": "Ensure the sender closes the jobs channel so the range loop terminates cleanly.",
        "code": "func worker(jobs <-chan int, out chan<- int) {\n    for j := range jobs {\n        out <- j * j\n    }\n}",
    },
    {
        "pattern_id": "PAT12", "name": "Async Fetch with Error Guard", "category": "Web API",
        "kind": "pattern", "language": "JavaScript",
        "description": "Async/await HTTP fetch checking response.ok before parsing JSON.",
        "advice": "Remember fetch() does not reject on HTTP 4xx/5xx—always check response.ok.",
        "code": "async function fetchJson(url) {\n  const res = await fetch(url);\n  if (!res.ok) throw new Error(`HTTP ${res.status}`);\n  return await res.json();\n}",
    },
    {
        "pattern_id": "PAT13", "name": "SQL Window Ranking (CTE)", "category": "SQL",
        "kind": "pattern", "language": "SQL",
        "description": "Uses a Common Table Expression with ROW_NUMBER() for top-N-per-group queries.",
        "advice": "Index join/partition columns for large analytical tables.",
        "code": "WITH ranked AS (\n  SELECT user_id, amount, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY amount DESC) AS rn\n  FROM orders\n)\nSELECT user_id, amount FROM ranked WHERE rn <= 3;",
    },
    {
        "pattern_id": "PAT14", "name": "SQL Aggregated Left Join", "category": "SQL",
        "kind": "pattern", "language": "SQL",
        "description": "Aggregates metrics per group with HAVING filter over a LEFT JOIN.",
        "advice": "Use COUNT(right.id) instead of COUNT(*) to exclude unmatched NULL rows.",
        "code": "SELECT d.name, COUNT(e.id) AS cnt, AVG(e.salary) AS avg_sal\nFROM departments d LEFT JOIN employees e ON e.dept_id = d.id\nGROUP BY d.name HAVING COUNT(e.id) >= 5;",
    },
    {
        "pattern_id": "PAT15", "name": "Responsive CSS Grid Layout", "category": "Frontend",
        "kind": "pattern", "language": "HTML/CSS",
        "description": "Auto-fitting responsive multi-column card grid using modern CSS Grid.",
        "advice": "Combine minmax() with auto-fit for fluid layouts without brittle media queries.",
        "code": ".grid {\n  display: grid;\n  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));\n  gap: 1.5rem;\n}",
    },
    # --- Anti-Patterns & Common Bugs (super valuable for code review!) ---
    {
        "pattern_id": "ANTI01", "name": "Naive Exponential Recursion", "category": "Performance",
        "kind": "anti_pattern", "language": "Python",
        "description": "Recomputes overlapping subproblems exponentially — O(2^n) time complexity.",
        "advice": "Add memoization (@lru_cache) or rewrite as an iterative O(n) loop.",
        "code": "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)",
    },
    {
        "pattern_id": "ANTI02", "name": "Mutable Default Argument", "category": "Bug Risk",
        "kind": "anti_pattern", "language": "Python",
        "description": "Default list/dict argument is evaluated once and shared across all calls.",
        "advice": "Default to None and create a new list/dict inside the function body.",
        "code": "def add_item(item, bucket=[]):\n    bucket.append(item)\n    return bucket",
    },
    {
        "pattern_id": "ANTI03", "name": "Bare Except Swallowing Errors", "category": "Reliability",
        "kind": "anti_pattern", "language": "Python",
        "description": "Catches every exception silently—including KeyboardInterrupt—hiding root causes.",
        "advice": "Catch specific exception types and log or handle them meaningfully.",
        "code": "try:\n    val = int(raw)\nexcept:\n    pass",
    },
    {
        "pattern_id": "ANTI04", "name": "Deeply Nested Arrow Code", "category": "Maintainability",
        "kind": "anti_pattern", "language": "Python",
        "description": "Excessive nested loops and conditionals raise cognitive complexity sharply.",
        "advice": "Use guard clauses, early returns, and focused helper functions.",
        "code": "def process(items):\n    out = []\n    for g in items:\n        if g:\n            for row in g:\n                if 'score' in row:\n                    if row['score'] >= 0:\n                        if row['score'] <= 100:\n                            out.append(row['score'])\n    return out",
    },
    {
        "pattern_id": "ANTI05", "name": "Unchecked Division by Zero", "category": "Bug Risk",
        "kind": "anti_pattern", "language": "Python",
        "description": "Computes an average without guarding against an empty collection (ZeroDivisionError).",
        "advice": "Guard with `if not values: return 0.0` before dividing by len(values).",
        "code": "def average(values):\n    total = 0\n    count = 0\n    for v in values:\n        total += v\n        count += 1\n    return total / count",
    },
    {
        "pattern_id": "ANTI06", "name": "Unsafe Dynamic Execution (eval/exec)", "category": "Security",
        "kind": "anti_pattern", "language": "Python",
        "description": "Executing dynamic strings allows arbitrary code injection if input is untrusted.",
        "advice": "Use ast.literal_eval for data literals or explicit dispatch tables.",
        "code": "def run_expr(user_input):\n    return eval(user_input)",
    },
    {
        "pattern_id": "ANTI07", "name": "SQL Wildcard SELECT *", "category": "Performance",
        "kind": "anti_pattern", "language": "SQL",
        "description": "Fetches all columns indiscriminately, hurting network I/O and index coverage.",
        "advice": "List only the specific columns your query or application requires.",
        "code": "SELECT * FROM orders WHERE status = 'pending';",
    },
    {
        "pattern_id": "ANTI08", "name": "SQL String Concatenation Risk", "category": "Security",
        "kind": "anti_pattern", "language": "Python",
        "description": "Interpolating user input directly into SQL queries creates SQL injection risk.",
        "advice": "Always use parameterized queries (placeholders) via your DB driver.",
        "code": "def get_user(cursor, name):\n    query = f\"SELECT id, email FROM users WHERE name = '{name}'\"\n    cursor.execute(query)\n    return cursor.fetchall()",
    },
    {
        "pattern_id": "ANTI09", "name": "Unclosed File Handle", "category": "Resource Leak",
        "kind": "anti_pattern", "language": "Python",
        "description": "Opening a file without a context manager risks leaking descriptors on exceptions.",
        "advice": "Use `with open(path, encoding='utf-8') as f:`.",
        "code": "def read_data(path):\n    f = open(path, 'r')\n    data = f.read()\n    return data",
    },
    {
        "pattern_id": "ANTI10", "name": "Missing Null / Bounds Check (C)", "category": "Memory Safety",
        "kind": "anti_pattern", "language": "C",
        "description": "Allocating heap memory without verifying non-NULL or checking length bounds.",
        "advice": "Always validate malloc return values and array bounds before dereferencing.",
        "code": "int* make_buf(int n) {\n    int* p = malloc(n * sizeof(int));\n    p[0] = 42;\n    return p;\n}",
    },
    {
        "pattern_id": "ANTI11", "name": "Swallowed Error in Go", "category": "Reliability",
        "kind": "anti_pattern", "language": "Go",
        "description": "Discarding returned error values masks I/O and parsing failures silently.",
        "advice": "Explicitly inspect `if err != nil { return err }` or log with context.",
        "code": "func load(path string) []byte {\n    b, _ := os.ReadFile(path)\n    return b\n}",
    },
    {
        "pattern_id": "ANTI12", "name": "Inline DOM HTML Injection Risk", "category": "Security",
        "kind": "anti_pattern", "language": "JavaScript",
        "description": "Writing untrusted strings into innerHTML enables Cross-Site Scripting (XSS).",
        "advice": "Use textContent or sanitize HTML strictly before rendering.",
        "code": "function showComment(el, text) {\n  el.innerHTML = '<div>' + text + '</div>';\n}",
    },
    {
        "pattern_id": "ANTI13", "name": "Inline CSS Style Sprawl", "category": "Maintainability",
        "kind": "anti_pattern", "language": "HTML/CSS",
        "description": "Hardcoding inline style attributes duplicates design rules and breaks theming.",
        "advice": "Extract styles into reusable CSS classes or custom properties.",
        "code": "<div style=\"color:#111;background:#eee;padding:12px;margin:8px;\">Notice</div>",
    },
    {
        "pattern_id": "ANTI14", "name": "O(n^2) Duplicate Lookup Loop", "category": "Performance",
        "kind": "anti_pattern", "language": "Python",
        "description": "Using nested loops or `x in list` inside a loop produces quadratic runtime.",
        "advice": "Convert membership lookups to a `set` or `dict` for O(1) average lookup.",
        "code": "def find_duplicates(items):\n    dups = []\n    for i in range(len(items)):\n        for j in range(i + 1, len(items)):\n            if items[i] == items[j] and items[i] not in dups:\n                dups.append(items[i])\n    return dups",
    },
    {
        "pattern_id": "ANTI15", "name": "Loop String Concatenation", "category": "Performance",
        "kind": "anti_pattern", "language": "Python",
        "description": "Repeatedly using `+=` on strings in a loop causes extra allocations.",
        "advice": "Accumulate pieces in a list and finish with `''.join(parts)`.",
        "code": "def join_words(words):\n    result = ''\n    for w in words:\n        result = result + w + ' '\n    return result",
    },
    {
        "pattern_id": "ANTI16", "name": "Unchecked Array Index (Java)", "category": "Bug Risk",
        "kind": "anti_pattern", "language": "Java",
        "description": "Looping with `<= arr.length` triggers ArrayIndexOutOfBoundsException.",
        "advice": "Use strict `< arr.length` or enhanced for-each loops.",
        "code": "int sum = 0;\nfor (int i = 0; i <= arr.length; i++) {\n    sum += arr[i];\n}",
    },
    # --- Additional utility & OOP patterns to reach 60+ rich references ---
    {
        "pattern_id": "UTIL01", "name": "CSV DictReader Aggregation", "category": "Data Processing",
        "kind": "pattern", "language": "Python",
        "description": "Streams CSV rows as dictionaries and aggregates a numeric column safely.",
        "advice": "Handle malformed numeric values explicitly when ingesting external CSVs.",
        "code": "import csv\ndef sum_column(path, col):\n    total = 0.0\n    with open(path, encoding='utf-8') as f:\n        for row in csv.DictReader(f):\n            total += float(row.get(col, 0))\n    return total",
    },
    {
        "pattern_id": "UTIL02", "name": "Python Dataclass Entity", "category": "OOP",
        "kind": "pattern", "language": "Python",
        "description": "Concise immutable or stateful domain model using @dataclass.",
        "advice": "Consider frozen=True for value objects to make instances hashable and safer.",
        "code": "from dataclasses import dataclass\n@dataclass\nclass Account:\n    owner: str\n    balance: float = 0.0\n    def deposit(self, amt: float) -> None:\n        if amt <= 0: raise ValueError('Positive only')\n        self.balance += amt",
    },
    {
        "pattern_id": "UTIL03", "name": "Matrix Transpose Comprehension", "category": "Data Processing",
        "kind": "pattern", "language": "Python",
        "description": "Swaps rows and columns of a 2D matrix with a nested list comprehension.",
        "advice": "Check for empty or ragged matrices before transposing.",
        "code": "def transpose(matrix):\n    if not matrix: return []\n    return [[row[i] for row in matrix] for i in range(len(matrix[0]))]",
    },
    {
        "pattern_id": "UTIL04", "name": "Recursive Array Flatten", "category": "Recursion",
        "kind": "algorithm", "language": "JavaScript",
        "description": "Recursively flattens arbitrarily nested arrays into a single flat list.",
        "advice": "Modern JS provides Array.prototype.flat(Infinity) natively.",
        "code": "function flatten(arr) {\n  const out = [];\n  for (const el of arr) {\n    if (Array.isArray(el)) out.push(...flatten(el));\n    else out.push(el);\n  }\n  return out;\n}",
    },
    {
        "pattern_id": "UTIL05", "name": "Chunk List Utility", "category": "Arrays",
        "kind": "pattern", "language": "JavaScript",
        "description": "Splits a flat list into fixed-size batches using Array.slice.",
        "advice": "Guard against size <= 0 to prevent an infinite loop.",
        "code": "function chunk(items, size) {\n  if (size <= 0) throw new Error('Invalid size');\n  const out = [];\n  for (let i = 0; i < items.length; i += size) out.push(items.slice(i, i + size));\n  return out;\n}",
    },
    {
        "pattern_id": "UTIL06", "name": "Parallel Promise.all Fetch", "category": "Async / Web",
        "kind": "pattern", "language": "JavaScript",
        "description": "Dispatches independent HTTP requests concurrently instead of sequentially.",
        "advice": "Use Promise.allSettled when partial failures should not abort the whole batch.",
        "code": "async function loadAll(urls) {\n  return Promise.all(urls.map(u => fetch(u).then(r => r.json())));\n}",
    },
    {
        "pattern_id": "UTIL07", "name": "Java Streams Filter/Map/Sort", "category": "Functional",
        "kind": "pattern", "language": "Java",
        "description": "Declarative pipeline filtering nulls, normalizing strings, and sorting.",
        "advice": "Keep stream lambdas side-effect-free for clarity and safety.",
        "code": "List<String> out = names.stream()\n    .filter(s -> s != null && !s.isBlank())\n    .map(s -> s.trim().toUpperCase())\n    .sorted()\n    .collect(Collectors.toList());",
    },
    {
        "pattern_id": "UTIL08", "name": "Go Explicit Error Wrapping", "category": "Error Handling",
        "kind": "pattern", "language": "Go",
        "description": "Parses input and validates domain bounds with idiomatic (value, error) returns.",
        "advice": "Wrap errors with fmt.Errorf('...: %w', err) to preserve error inspection.",
        "code": "func ParsePort(raw string) (int, error) {\n    p, err := strconv.Atoi(raw)\n    if err != nil { return 0, err }\n    if p < 1 || p > 65535 { return 0, errors.New(\"invalid port\") }\n    return p, nil\n}",
    },
    {
        "pattern_id": "UTIL09", "name": "C++ Generic Template Function", "category": "Generics",
        "kind": "pattern", "language": "C++",
        "description": "Type-generic maximum helper leveraging STL std::max_element.",
        "advice": "Guard empty containers before dereferencing iterators.",
        "code": "template <typename T>\nT maxVal(const std::vector<T>& v) {\n    if (v.empty()) throw std::invalid_argument(\"empty\");\n    return *std::max_element(v.begin(), v.end());\n}",
    },
    {
        "pattern_id": "UTIL10", "name": "C Two-Pointer Array Reverse", "category": "Arrays",
        "kind": "algorithm", "language": "C",
        "description": "Reverses an integer array in-place in O(n) time and O(1) space.",
        "advice": "Verify pointer is non-NULL and length >= 0 at API boundaries.",
        "code": "void reverse(int* arr, int n) {\n    for (int i = 0, j = n - 1; i < j; i++, j--) {\n        int t = arr[i]; arr[i] = arr[j]; arr[j] = t;\n    }\n}",
    },
    {
        "pattern_id": "UTIL11", "name": "Rust Result & Option Matching", "category": "Error Handling",
        "kind": "pattern", "language": "Rust",
        "description": "Explicitly maps parse errors and validates positive bounds via Result<T, E>.",
        "advice": "Prefer returning Result over unwrap() in library and user-facing code.",
        "code": "pub fn parse_pos(s: &str) -> Result<u32, String> {\n    let v: i32 = s.trim().parse().map_err(|e| format!(\"{e}\"))?;\n    if v <= 0 { Err(\"must be > 0\".into()) } else { Ok(v as u32) }\n}",
    },
    {
        "pattern_id": "UTIL12", "name": "Input Validation Filter", "category": "Validation",
        "kind": "pattern", "language": "Python",
        "description": "Safely trims, validates digits, and filters positive integer inputs.",
        "advice": "Watch negative numbers or Unicode digits if strict ASCII integers are required.",
        "code": "def parse_positives(items):\n    out = []\n    for x in items:\n        s = x.strip()\n        if s.isdigit() and int(s) > 0:\n            out.append(int(s))\n    return out",
    },
    {
        "pattern_id": "UTIL13", "name": "SQL CASE Tier Classification", "category": "SQL",
        "kind": "pattern", "language": "SQL",
        "description": "Categorizes numeric values into human-readable tiers directly in SQL.",
        "advice": "Keep CASE branches ordered from highest/most specific to catch-all ELSE.",
        "code": "SELECT id, amount,\n  CASE WHEN amount >= 500 THEN 'High' WHEN amount >= 100 THEN 'Medium' ELSE 'Low' END AS tier\nFROM orders;",
    },
    {
        "pattern_id": "UTIL14", "name": "HTML Accessible Form", "category": "Frontend",
        "kind": "pattern", "language": "HTML/CSS",
        "description": "Semantic form pairing explicit <label for> bindings with native validation.",
        "advice": "Always pair server-side validation with HTML5 input constraints.",
        "code": "<form method=\"post\" action=\"/submit\">\n  <label for=\"email\">Email</label>\n  <input id=\"email\" type=\"email\" required />\n  <button type=\"submit\">Submit</button>\n</form>",
    },
    {
        "pattern_id": "UTIL15", "name": "C File Line Counter", "category": "I/O Safety",
        "kind": "pattern", "language": "C",
        "description": "Counts newline characters from a file stream and closes the handle.",
        "advice": "Check fopen() for NULL before reading and always call fclose().",
        "code": "int count_lines(const char* path) {\n    FILE* fp = fopen(path, \"r\");\n    if (!fp) return -1;\n    int ch, n = 0;\n    while ((ch = fgetc(fp)) != EOF) if (ch == '\\n') n++;\n    fclose(fp);\n    return n;\n}",
    },
    {
        "pattern_id": "UTIL16", "name": "Iterative Fibonacci (O(1) Space)", "category": "Dynamic Programming",
        "kind": "algorithm", "language": "Java",
        "description": "Computes Fibonacci numbers in O(n) time and O(1) auxiliary space.",
        "advice": "Use BigInteger for n > 92 in Java to avoid 64-bit signed long overflow.",
        "code": "public long fib(int n) {\n    if (n <= 1) return n;\n    long a = 0, b = 1;\n    for (int i = 2; i <= n; i++) { long c = a + b; a = b; b = c; }\n    return b;\n}",
    },
    {
        "pattern_id": "UTIL17", "name": "TypeScript Result Discriminated Union", "category": "Error Handling",
        "kind": "pattern", "language": "TypeScript",
        "description": "Models success/failure explicitly via tagged union types instead of exceptions.",
        "advice": "Enables exhaustive compile-time narrowing on `result.ok`.",
        "code": "type Result<T, E = Error> = { ok: true; value: T } | { ok: false; error: E };\nfunction unwrapOr<T>(r: Result<T>, fb: T): T { return r.ok ? r.value : fb; }",
    },
    {
        "pattern_id": "UTIL18", "name": "SQL Filtered Partial Index", "category": "Database",
        "kind": "pattern", "language": "SQL",
        "description": "Creates a composite partial index targeting active non-cancelled rows.",
        "advice": "Partial indexes reduce write overhead and storage size for skewed statuses.",
        "code": "CREATE INDEX idx_orders_active ON orders (customer_id, created_at DESC) WHERE status <> 'cancelled';",
    },
]


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(PATTERNS)
    out = DATA_DIR / "code_patterns.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} curated patterns to {out}")
    print(df["kind"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Reproducibly build `data/code_dataset.csv` with diverse 10-language snippets and static features.

Each language includes multiple distinct algorithm/application archetypes (algorithms,
data structures, API/IO helpers, classes/structs, queries, UI components, utilities)
and realistic style/quality variants (documented clean, terse, smelly/nested, extended).
Every row carries an `archetype_id` so train/test evaluation uses GroupShuffleSplit
with zero archetype leakage.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR  # noqa: E402
from src.static_analysis import (  # noqa: E402
    analyze_static,
    compute_rubric_quality_score,
    static_metrics_to_ml_features,
)

# 12 distinct archetypes per language (120 distinct base programs)
ARCHETYPES: dict[str, list[tuple[str, str]]] = {
    "Python": [
        ("py_bsearch", '''def binary_search(nums: list[int], target: int) -> int:
    """Return index of target in sorted list or -1."""
    left, right = 0, len(nums) - 1
    while left <= right:
        mid = left + (right - left) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1'''),
        ("py_mergesort", '''def merge_sort(items: list[int]) -> list[int]:
    if len(items) <= 1:
        return items
    mid = len(items) // 2
    left = merge_sort(items[:mid])
    right = merge_sort(items[mid:])
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i]); i += 1
        else:
            merged.append(right[j]); j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged'''),
        ("py_bfs", '''from collections import deque

def bfs_shortest_path(graph: dict[str, list[str]], start: str, goal: str) -> list[str]:
    queue = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        node = path[-1]
        if node == goal:
            return path
        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(path + [neighbor])
    return []'''),
        ("py_fib_memo", '''from functools import lru_cache

@lru_cache(maxsize=None)
def fibonacci(n: int) -> int:
    if n < 0:
        raise ValueError("n must be non-negative")
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)'''),
        ("py_lru", '''from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.store: OrderedDict[str, int] = OrderedDict()

    def get(self, key: str) -> int:
        if key not in self.store:
            return -1
        self.store.move_to_end(key)
        return self.store[key]

    def put(self, key: str, value: int) -> None:
        self.store[key] = value
        self.store.move_to_end(key)
        if len(self.store) > self.capacity:
            self.store.popitem(last=False)'''),
        ("py_csv_reader", '''import csv
from pathlib import Path

def load_sales(csv_path: str) -> float:
    total = 0.0
    with Path(csv_path).open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            amount = float(row.get("amount", 0.0))
            if amount > 0:
                total += amount
    return round(total, 2)'''),
        ("py_word_freq", '''import re
from collections import Counter

def top_words(text: str, k: int = 5) -> list[tuple[str, int]]:
    tokens = re.findall(r"[a-z]+", text.lower())
    stop = {"the", "and", "is", "in", "to", "of"}
    filtered = [t for t in tokens if t not in stop and len(t) > 2]
    return Counter(filtered).most_common(k)'''),
        ("py_dataclass", '''from dataclasses import dataclass

@dataclass
class BankAccount:
    owner: str
    balance: float = 0.0

    def deposit(self, amount: float) -> None:
        if amount <= 0:
            raise ValueError("Deposit must be positive")
        self.balance += amount

    def withdraw(self, amount: float) -> bool:
        if amount > self.balance:
            return False
        self.balance -= amount
        return True'''),
        ("py_matrix", '''def transpose(matrix: list[list[int]]) -> list[list[int]]:
    if not matrix:
        return []
    rows, cols = len(matrix), len(matrix[0])
    return [[matrix[r][c] for r in range(rows)] for c in range(cols)]'''),
        ("py_anagram", '''def group_anagrams(words: list[str]) -> list[list[str]]:
    buckets: dict[str, list[str]] = {}
    for word in words:
        key = "".join(sorted(word.lower()))
        buckets.setdefault(key, []).append(word)
    return list(buckets.values())'''),
        ("py_retry", '''import time
from typing import Callable, TypeVar

T = TypeVar("T")

def retry_call(fn: Callable[[], T], attempts: int = 3, delay: float = 0.2) -> T:
    last_err: Exception | None = None
    for idx in range(attempts):
        try:
            return fn()
        except RuntimeError as exc:
            last_err = exc
            time.sleep(delay * (2 ** idx))
    raise RuntimeError(f"Failed after {attempts} attempts") from last_err'''),
        ("py_validator", '''def parse_positive_ints(raw_items: list[str]) -> list[int]:
    result = []
    for item in raw_items:
        stripped = item.strip()
        if stripped.isdigit():
            val = int(stripped)
            if val > 0:
                result.append(val)
    return result'''),
    ],
    "JavaScript": [
        ("js_debounce", '''function debounce(fn, wait = 250) {
  let timer = null;
  return function (...args) {
    clearTimeout(timer);
    timer = setTimeout(() => fn.apply(this, args), wait);
  };
}
export default debounce;'''),
        ("js_fetch", '''async function fetchUsers(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`HTTP error: ${response.status}`);
  }
  const data = await response.json();
  return data.map((user) => ({ id: user.id, name: user.name }));
}'''),
        ("js_group", '''const groupBy = (items, keyFn) => {
  return items.reduce((acc, item) => {
    const key = keyFn(item);
    acc[key] = acc[key] || [];
    acc[key].push(item);
    return acc;
  }, {});
};'''),
        ("js_emitter", '''class EventEmitter {
  constructor() {
    this.listeners = new Map();
  }
  on(event, callback) {
    const list = this.listeners.get(event) || [];
    list.push(callback);
    this.listeners.set(event, list);
  }
  emit(event, payload) {
    const list = this.listeners.get(event) || [];
    list.forEach((cb) => cb(payload));
  }
}'''),
        ("js_flatten", '''function flattenArray(arr) {
  const output = [];
  for (const item of arr) {
    if (Array.isArray(item)) {
      output.push(...flattenArray(item));
    } else {
      output.push(item);
    }
  }
  return output;
}'''),
        ("js_palindrome", '''function isPalindrome(text) {
  const clean = text.toLowerCase().replace(/[^a-z0-9]/g, "");
  let left = 0;
  let right = clean.length - 1;
  while (left < right) {
    if (clean[left] !== clean[right]) return false;
    left += 1;
    right -= 1;
  }
  return true;
}'''),
        ("js_chunk", '''function chunkList(items, size) {
  if (size <= 0) throw new Error("Size must be positive");
  const chunks = [];
  for (let i = 0; i < items.length; i += size) {
    chunks.push(items.slice(i, i + size));
  }
  return chunks;
}'''),
        ("js_promise", '''async function loadDashboard(userId) {
  const [profile, orders, alerts] = await Promise.all([
    fetch(`/api/users/${userId}`).then((r) => r.json()),
    fetch(`/api/orders/${userId}`).then((r) => r.json()),
    fetch(`/api/alerts/${userId}`).then((r) => r.json()),
  ]);
  return { profile, orders, unread: alerts.filter((a) => !a.read).length };
}'''),
        ("js_memo", '''function memoize(fn) {
  const cache = new Map();
  return (...args) => {
    const key = JSON.stringify(args);
    if (cache.has(key)) return cache.get(key);
    const result = fn(...args);
    cache.set(key, result);
    return result;
  };
}'''),
        ("js_dom", '''function renderList(containerId, items) {
  const container = document.getElementById(containerId);
  if (!container) return;
  container.innerHTML = "";
  items.forEach((label) => {
    const li = document.createElement("li");
    li.textContent = label;
    container.appendChild(li);
  });
}'''),
        ("js_deepclone", '''function deepClone(value) {
  if (value === null || typeof value !== "object") return value;
  if (Array.isArray(value)) return value.map(deepClone);
  const copy = {};
  for (const [k, v] of Object.entries(value)) {
    copy[k] = deepClone(v);
  }
  return copy;
}'''),
        ("js_throttle", '''function throttle(fn, limitMs) {
  let lastRun = 0;
  return function (...args) {
    const now = Date.now();
    if (now - lastRun >= limitMs) {
      lastRun = now;
      return fn.apply(this, args);
    }
  };
}'''),
    ],
    "TypeScript": [
        ("ts_interface", '''export interface UserProfile {
  id: string;
  email: string;
  role: "admin" | "member" | "guest";
  isActive: boolean;
}

export function formatUserLabel(user: UserProfile): string {
  return `${user.email} (${user.role})`;
}'''),
        ("ts_result", '''export type Result<T, E = Error> =
  | { ok: true; value: T }
  | { ok: false; error: E };

export function unwrapOr<T>(result: Result<T>, fallback: T): T {
  return result.ok ? result.value : fallback;
}'''),
        ("ts_cache", '''export class TypedCache<K, V> {
  private readonly store = new Map<K, V>();

  set(key: K, value: V): void {
    this.store.set(key, value);
  }

  get(key: K): V | undefined {
    return this.store.get(key);
  }

  has(key: K): boolean {
    return this.store.has(key);
  }
}'''),
        ("ts_filter", '''interface Product {
  sku: string;
  price: number;
  inStock: boolean;
}

export function getAvailableTotal(products: readonly Product[]): number {
  return products
    .filter((p): p is Product => p.inStock && p.price > 0)
    .reduce((sum, p) => sum + p.price, 0);
}'''),
        ("ts_enum", '''export enum HttpStatus {
  Ok = 200,
  BadRequest = 400,
  Unauthorized = 401,
  NotFound = 404,
  ServerError = 500,
}

export function isRetryable(status: HttpStatus): boolean {
  return status === HttpStatus.ServerError;
}'''),
        ("ts_pick", '''export function pickFields<T extends object, K extends keyof T>(
  source: T,
  keys: readonly K[]
): Pick<T, K> {
  const result = {} as Pick<T, K>;
  for (const key of keys) {
    result[key] = source[key];
  }
  return result;
}'''),
        ("ts_api", '''interface ApiResponse<T> {
  data: T;
  timestamp: string;
}

export async function fetchJson<T>(endpoint: string): Promise<T> {
  const res = await fetch(endpoint);
  if (!res.ok) {
    throw new Error(`Request failed with ${res.status}`);
  }
  const body = (await res.json()) as ApiResponse<T>;
  return body.data;
}'''),
        ("ts_stack", '''export class Stack<T> {
  private items: T[] = [];

  push(item: T): void {
    this.items.push(item);
  }

  pop(): T | undefined {
    return this.items.pop();
  }

  peek(): T | undefined {
    return this.items[this.items.length - 1];
  }

  get size(): number {
    return this.items.length;
  }
}'''),
        ("ts_partial", '''interface Config {
  host: string;
  port: number;
  retries: number;
}

const DEFAULT_CONFIG: Config = { host: "localhost", port: 8080, retries: 3 };

export function resolveConfig(overrides: Partial<Config>): Config {
  return { ...DEFAULT_CONFIG, ...overrides };
}'''),
        ("ts_guard", '''type Shape =
  | { kind: "circle"; radius: number }
  | { kind: "rect"; width: number; height: number };

export function computeArea(shape: Shape): number {
  switch (shape.kind) {
    case "circle":
      return Math.PI * shape.radius ** 2;
    case "rect":
      return shape.width * shape.height;
  }
}'''),
        ("ts_debounce", '''export function createDebouncer<T extends (...args: never[]) => void>(
  callback: T,
  delayMs: number
): (...args: Parameters<T>) => void {
  let handle: ReturnType<typeof setTimeout> | undefined;
  return (...args: Parameters<T>): void => {
    if (handle !== undefined) clearTimeout(handle);
    handle = setTimeout(() => callback(...args), delayMs);
  };
}'''),
        ("ts_paginate", '''export interface Page<T> {
  items: T[];
  page: number;
  totalPages: number;
}

export function paginate<T>(items: T[], page: number, pageSize: number): Page<T> {
  const safeSize = Math.max(1, pageSize);
  const start = (page - 1) * safeSize;
  return {
    items: items.slice(start, start + safeSize),
    page,
    totalPages: Math.ceil(items.length / safeSize),
  };
}'''),
    ],
    "Java": [
        ("java_twosum", '''import java.util.HashMap;
import java.util.Map;

public class TwoSumSolver {
    public static int[] findIndices(int[] nums, int target) {
        Map<Integer, Integer> seen = new HashMap<>();
        for (int i = 0; i < nums.length; i++) {
            int need = target - nums[i];
            if (seen.containsKey(need)) {
                return new int[] { seen.get(need), i };
            }
            seen.put(nums[i], i);
        }
        return new int[] {};
    }
}'''),
        ("java_bsearch", '''public class SearchUtils {
    public static int binarySearch(int[] arr, int target) {
        int low = 0;
        int high = arr.length - 1;
        while (low <= high) {
            int mid = low + (high - low) / 2;
            if (arr[mid] == target) return mid;
            if (arr[mid] < target) low = mid + 1;
            else high = mid - 1;
        }
        return -1;
    }
}'''),
        ("java_stream", '''import java.util.List;
import java.util.stream.Collectors;

public class NameFilter {
    public static List<String> normalize(List<String> names) {
        return names.stream()
                .filter(n -> n != null && !n.isBlank())
                .map(String::trim)
                .map(String::toUpperCase)
                .sorted()
                .collect(Collectors.toList());
    }
}'''),
        ("java_singleton", '''public final class AppLogger {
    private static volatile AppLogger instance;

    private AppLogger() {}

    public static AppLogger getInstance() {
        if (instance == null) {
            synchronized (AppLogger.class) {
                if (instance == null) {
                    instance = new AppLogger();
                }
            }
        }
        return instance;
    }
}'''),
        ("java_stack", '''import java.util.ArrayDeque;
import java.util.Deque;

public class BracketChecker {
    public static boolean isBalanced(String expr) {
        Deque<Character> stack = new ArrayDeque<>();
        for (char ch : expr.toCharArray()) {
            if (ch == '(' || ch == '[' || ch == '{') {
                stack.push(ch);
            } else if (ch == ')' || ch == ']' || ch == '}') {
                if (stack.isEmpty()) return false;
                char open = stack.pop();
                if ((ch == ')' && open != '(') || (ch == ']' && open != '[') || (ch == '}' && open != '{')) {
                    return false;
                }
            }
        }
        return stack.isEmpty();
    }
}'''),
        ("java_record", '''public record StudentGrade(String name, double score) {
    public StudentGrade {
        if (score < 0.0 || score > 100.0) {
            throw new IllegalArgumentException("Score out of range");
        }
    }

    public boolean isPassing() {
        return score >= 60.0;
    }
}'''),
        ("java_freq", '''import java.util.HashMap;
import java.util.Map;

public class WordCounter {
    public static Map<String, Integer> count(String[] words) {
        Map<String, Integer> freq = new HashMap<>();
        for (String w : words) {
            freq.put(w.toLowerCase(), freq.getOrDefault(w.toLowerCase(), 0) + 1);
        }
        return freq;
    }
}'''),
        ("java_fib", '''public class FibonacciCalc {
    public static long compute(int n) {
        if (n <= 1) return n;
        long prev = 0, curr = 1;
        for (int i = 2; i <= n; i++) {
            long next = prev + curr;
            prev = curr;
            curr = next;
        }
        return curr;
    }
}'''),
        ("java_matrix", '''public class MatrixOps {
    public static int sumDiagonal(int[][] grid) {
        int sum = 0;
        for (int i = 0; i < grid.length; i++) {
            sum += grid[i][i];
        }
        return sum;
    }
}'''),
        ("java_builder", '''public class QueryConfig {
    private final String host;
    private final int timeoutMs;

    private QueryConfig(Builder builder) {
        this.host = builder.host;
        this.timeoutMs = builder.timeoutMs;
    }

    public static class Builder {
        private String host = "localhost";
        private int timeoutMs = 3000;

        public Builder host(String host) { this.host = host; return this; }
        public Builder timeoutMs(int ms) { this.timeoutMs = ms; return this; }
        public QueryConfig build() { return new QueryConfig(this); }
    }
}'''),
        ("java_list", '''import java.util.ArrayList;
import java.util.List;

public class EvenExtractor {
    public static List<Integer> filterEvens(int[] values) {
        List<Integer> evens = new ArrayList<>();
        for (int val : values) {
            if (val % 2 == 0) {
                evens.add(val);
            }
        }
        return evens;
    }
}'''),
        ("java_prime", '''public class PrimeUtil {
    public static boolean isPrime(int number) {
        if (number <= 1) return false;
        for (int d = 2; d * d <= number; d++) {
            if (number % d == 0) return false;
        }
        return true;
    }
}'''),
    ],
    "C++": [
        ("cpp_qsort", '''#include <vector>
#include <utility>

int partitionVec(std::vector<int>& arr, int low, int high) {
    int pivot = arr[high];
    int i = low - 1;
    for (int j = low; j < high; ++j) {
        if (arr[j] <= pivot) {
            ++i;
            std::swap(arr[i], arr[j]);
        }
    }
    std::swap(arr[i + 1], arr[high]);
    return i + 1;
}

void quickSort(std::vector<int>& arr, int low, int high) {
    if (low < high) {
        int p = partitionVec(arr, low, high);
        quickSort(arr, low, p - 1);
        quickSort(arr, p + 1, high);
    }
}'''),
        ("cpp_smartptr", '''#include <memory>
#include <string>

struct Node {
    std::string label;
    std::unique_ptr<Node> next;
    explicit Node(std::string lbl) : label(std::move(lbl)), next(nullptr) {}
};

std::unique_ptr<Node> makeChain(const std::string& first, const std::string& second) {
    auto head = std::make_unique<Node>(first);
    head->next = std::make_unique<Node>(second);
    return head;
}'''),
        ("cpp_map", '''#include <unordered_map>
#include <vector>
#include <string>

std::unordered_map<std::string, int> countTokens(const std::vector<std::string>& tokens) {
    std::unordered_map<std::string, int> freq;
    for (const auto& token : tokens) {
        ++freq[token];
    }
    return freq;
}'''),
        ("cpp_template", '''#include <algorithm>
#include <vector>

template <typename T>
T findMaxElement(const std::vector<T>& data) {
    if (data.empty()) {
        throw std::invalid_argument("Input vector is empty");
    }
    return *std::max_element(data.begin(), data.end());
}'''),
        ("cpp_bfs", '''#include <queue>
#include <vector>

std::vector<int> bfsOrder(const std::vector<std::vector<int>>& adj, int start) {
    std::vector<bool> visited(adj.size(), false);
    std::queue<int> q;
    std::vector<int> order;
    visited[start] = true;
    q.push(start);
    while (!q.empty()) {
        int u = q.front(); q.pop();
        order.push_back(u);
        for (int v : adj[u]) {
            if (!visited[v]) { visited[v] = true; q.push(v); }
        }
    }
    return order;
}'''),
        ("cpp_raii", '''#include <fstream>
#include <string>
#include <vector>

std::vector<std::string> readLines(const std::string& filename) {
    std::ifstream file(filename);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(file, line)) {
        lines.push_back(line);
    }
    return lines;
}'''),
        ("cpp_kadane", '''#include <vector>
#include <algorithm>

int maxSubarraySum(const std::vector<int>& nums) {
    int best = nums[0];
    int current = nums[0];
    for (size_t i = 1; i < nums.size(); ++i) {
        current = std::max(nums[i], current + nums[i]);
        best = std::max(best, current);
    }
    return best;
}'''),
        ("cpp_class", '''#include <cmath>

class Vector2D {
public:
    double x, y;
    Vector2D(double xVal, double yVal) : x(xVal), y(yVal) {}
    double magnitude() const { return std::sqrt(x * x + y * y); }
    Vector2D operator+(const Vector2D& other) const {
        return Vector2D(x + other.x, y + other.y);
    }
};'''),
        ("cpp_sort", '''#include <algorithm>
#include <vector>

void sortDescending(std::vector<int>& values) {
    std::sort(values.begin(), values.end(), [](int a, int b) {
        return a > b;
    });
}'''),
        ("cpp_bsearch", '''#include <vector>

int binarySearchCpp(const std::vector<int>& nums, int target) {
    int left = 0, right = static_cast<int>(nums.size()) - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (nums[mid] == target) return mid;
        if (nums[mid] < target) left = mid + 1;
        else right = mid - 1;
    }
    return -1;
}'''),
        ("cpp_dp", '''#include <vector>

int climbStairs(int n) {
    if (n <= 2) return n;
    std::vector<int> dp(n + 1, 0);
    dp[1] = 1;
    dp[2] = 2;
    for (int i = 3; i <= n; ++i) {
        dp[i] = dp[i - 1] + dp[i - 2];
    }
    return dp[n];
}'''),
        ("cpp_cout", '''#include <iostream>
#include <vector>

void printStats(const std::vector<double>& scores) {
    double sum = 0.0;
    for (double s : scores) sum += s;
    double mean = scores.empty() ? 0.0 : sum / scores.size();
    std::cout << "Mean: " << mean << std::endl;
}'''),
    ],
    "C": [
        ("c_bsearch", '''#include <stdio.h>

int binary_search(const int arr[], int size, int target) {
    int left = 0;
    int right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target) return mid;
        if (arr[mid] < target) left = mid + 1;
        else right = mid - 1;
    }
    return -1;
}'''),
        ("c_linkedlist", '''#include <stdlib.h>

typedef struct Node {
    int value;
    struct Node* next;
} Node;

Node* push_front(Node* head, int value) {
    Node* node = (Node*)malloc(sizeof(Node));
    if (!node) return head;
    node->value = value;
    node->next = head;
    return node;
}'''),
        ("c_strcpy", '''#include <stddef.h>

size_t my_strlen(const char* s) {
    const char* p = s;
    while (*p != '\\0') {
        p++;
    }
    return (size_t)(p - s);
}'''),
        ("c_swap", '''#include <stdio.h>

void swap_ints(int* a, int* b) {
    int temp = *a;
    *a = *b;
    *b = temp;
}

int main(void) {
    int x = 3, y = 7;
    swap_ints(&x, &y);
    printf("x=%d y=%d\\n", x, y);
    return 0;
}'''),
        ("c_bubble", '''void bubble_sort(int arr[], int n) {
    for (int i = 0; i < n - 1; i++) {
        for (int j = 0; j < n - i - 1; j++) {
            if (arr[j] > arr[j + 1]) {
                int tmp = arr[j];
                arr[j] = arr[j + 1];
                arr[j + 1] = tmp;
            }
        }
    }
}'''),
        ("c_gcd", '''int gcd_euclid(int a, int b) {
    while (b != 0) {
        int rem = a % b;
        a = b;
        b = rem;
    }
    return a;
}'''),
        ("c_matrix", '''double array_average(const double* data, int len) {
    if (data == NULL || len <= 0) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < len; i++) {
        sum += data[i];
    }
    return sum / (double)len;
}'''),
        ("c_file", '''#include <stdio.h>

int count_lines(const char* path) {
    FILE* fp = fopen(path, "r");
    if (!fp) return -1;
    int ch, lines = 0;
    while ((ch = fgetc(fp)) != EOF) {
        if (ch == '\\n') lines++;
    }
    fclose(fp);
    return lines;
}'''),
        ("c_struct", '''#include <math.h>

typedef struct {
    double x;
    double y;
} Point;

double distance(Point a, Point b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    return sqrt(dx * dx + dy * dy);
}'''),
        ("c_reverse", '''void reverse_array(int* arr, int n) {
    int i = 0, j = n - 1;
    while (i < j) {
        int tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
        i++;
        j--;
    }
}'''),
        ("c_fact", '''unsigned long long factorial(unsigned int n) {
    unsigned long long acc = 1ULL;
    for (unsigned int i = 2; i <= n; i++) {
        acc *= i;
    }
    return acc;
}'''),
        ("c_calloc", '''#include <stdlib.h>

int* create_zero_buffer(int count) {
    if (count <= 0) return NULL;
    int* buf = (int*)calloc((size_t)count, sizeof(int));
    return buf;
}'''),
    ],
    "Go": [
        ("go_http", '''package main

import (
    "encoding/json"
    "net/http"
)

type Status struct {
    OK bool `json:"ok"`
}

func healthHandler(w http.ResponseWriter, r *http.Request) {
    w.Header().Set("Content-Type", "application/json")
    _ = json.NewEncoder(w).Encode(Status{OK: true})
}'''),
        ("go_worker", '''package main

func squareWorker(jobs <-chan int, results chan<- int) {
    for j := range jobs {
        results <- j * j
    }
}'''),
        ("go_map", '''package stats

func CountWords(words []string) map[string]int {
    counts := make(map[string]int, len(words))
    for _, w := range words {
        counts[w]++
    }
    return counts
}'''),
        ("go_error", '''package iohelp

import (
    "errors"
    "strconv"
)

func ParsePort(raw string) (int, error) {
    port, err := strconv.Atoi(raw)
    if err != nil {
        return 0, err
    }
    if port < 1 || port > 65535 {
        return 0, errors.New("port out of valid range")
    }
    return port, nil
}'''),
        ("go_struct", '''package geometry

import "math"

type Circle struct {
    Radius float64
}

func (c Circle) Area() float64 {
    return math.Pi * c.Radius * c.Radius
}'''),
        ("go_bsearch", '''package algo

func BinarySearch(nums []int, target int) int {
    low, high := 0, len(nums)-1
    for low <= high {
        mid := low + (high-low)/2
        if nums[mid] == target {
            return mid
        }
        if nums[mid] < target {
            low = mid + 1
        } else {
            high = mid - 1
        }
    }
    return -1
}'''),
        ("go_slice", '''package slices

func FilterPositive(nums []int) []int {
    var out []int
    for _, n := range nums {
        if n > 0 {
            out = append(out, n)
        }
    }
    return out
}'''),
        ("go_defer", '''package files

import "os"

func ReadAllBytes(path string) ([]byte, error) {
    f, err := os.Open(path)
    if err != nil {
        return nil, err
    }
    defer f.Close()
    return os.ReadFile(path)
}'''),
        ("go_mutex", '''package safe

import "sync"

type Counter struct {
    mu  sync.Mutex
    val int
}

func (c *Counter) Inc() {
    c.mu.Lock()
    defer c.mu.Unlock()
    c.val++
}'''),
        ("go_interface", '''package notify

import "fmt"

type Notifier interface {
    Send(msg string) error
}

type ConsoleNotifier struct{}

func (ConsoleNotifier) Send(msg string) error {
    _, err := fmt.Println(msg)
    return err
}'''),
        ("go_reverse", '''package text

func ReverseRunes(s string) string {
    runes := []rune(s)
    for i, j := 0, len(runes)-1; i < j; i, j = i+1, j-1 {
        runes[i], runes[j] = runes[j], runes[i]
    }
    return string(runes)
}'''),
        ("go_sum", '''package mathutil

func SumInts(values ...int) int {
    total := 0
    for _, v := range values {
        total += v
    }
    return total
}'''),
    ],
    "Rust": [
        ("rs_bsearch", '''pub fn binary_search(nums: &[i32], target: i32) -> Option<usize> {
    let mut low: usize = 0;
    let mut high: usize = nums.len();
    while low < high {
        let mid = low + (high - low) / 2;
        if nums[mid] == target {
            return Some(mid);
        } else if nums[mid] < target {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    None
}'''),
        ("rs_hashmap", '''use std::collections::HashMap;

pub fn word_frequencies(text: &str) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for word in text.split_whitespace() {
        *counts.entry(word.to_lowercase()).or_insert(0) += 1;
    }
    counts
}'''),
        ("rs_enum", '''pub enum Shape {
    Circle(f64),
    Rectangle { width: f64, height: f64 },
}

impl Shape {
    pub fn area(&self) -> f64 {
        match self {
            Shape::Circle(r) => std::f64::consts::PI * r * r,
            Shape::Rectangle { width, height } => width * height,
        }
    }
}'''),
        ("rs_result", '''use std::num::ParseIntError;

pub fn parse_positive(input: &str) -> Result<u32, String> {
    let value: i32 = input.trim().parse().map_err(|e: ParseIntError| e.to_string())?;
    if value <= 0 {
        Err(String::from("Value must be greater than zero"))
    } else {
        Ok(value as u32)
    }
}'''),
        ("rs_iter", '''pub fn sum_even_squares(nums: &[i32]) -> i32 {
    nums.iter()
        .filter(|&&n| n % 2 == 0)
        .map(|&n| n * n)
        .sum()
}'''),
        ("rs_trait", '''pub trait Summarizable {
    fn summary(&self) -> String;
}

pub struct Article {
    pub title: String,
    pub author: String,
}

impl Summarizable for Article {
    fn summary(&self) -> String {
        format!("{} by {}", self.title, self.author)
    }
}'''),
        ("rs_generic", '''pub fn largest<T: PartialOrd + Copy>(items: &[T]) -> Option<T> {
    let mut max_item = *items.first()?;
    for &item in &items[1..] {
        if item > max_item {
            max_item = item;
        }
    }
    Some(max_item)
}'''),
        ("rs_vec", '''pub fn dedup_sorted(values: &mut Vec<i32>) {
    values.sort();
    values.dedup();
}'''),
        ("rs_struct", '''#[derive(Debug, Clone)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub fn distance_to(&self, other: &Point) -> f64 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)).sqrt()
    }
}'''),
        ("rs_option", '''pub fn first_word(sentence: &str) -> &str {
    match sentence.find(' ') {
        Some(idx) => &sentence[..idx],
        None => sentence,
    }
}'''),
        ("rs_fib", '''pub fn fibonacci(n: u32) -> u64 {
    let (mut a, mut b) = (0u64, 1u64);
    for _ in 0..n {
        let next = a + b;
        a = b;
        b = next;
    }
    a
}'''),
        ("rs_file", '''use std::fs;
use std::io;

pub fn count_file_lines(path: &str) -> io::Result<usize> {
    let contents = fs::read_to_string(path)?;
    Ok(contents.lines().count())
}'''),
    ],
    "SQL": [
        ("sql_window", '''WITH ranked_orders AS (
    SELECT
        customer_id,
        order_date,
        total_amount,
        ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY total_amount DESC) AS rn
    FROM orders
    WHERE status = 'completed'
)
SELECT customer_id, order_date, total_amount
FROM ranked_orders
WHERE rn <= 3
ORDER BY total_amount DESC;'''),
        ("sql_join", '''SELECT
    d.department_name,
    COUNT(e.employee_id) AS headcount,
    ROUND(AVG(e.salary), 2) AS avg_salary
FROM departments d
LEFT JOIN employees e ON e.department_id = d.id
GROUP BY d.department_name
HAVING COUNT(e.employee_id) >= 5
ORDER BY avg_salary DESC;'''),
        ("sql_ddl", '''CREATE TABLE IF NOT EXISTS users (
    id BIGSERIAL PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE,
    display_name VARCHAR(100),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);'''),
        ("sql_update", '''UPDATE products
SET price = price * 0.90,
    updated_at = CURRENT_TIMESTAMP
WHERE category = 'clearance'
  AND stock_quantity > 0
  AND price > 10.00;'''),
        ("sql_insert", '''INSERT INTO audit_logs (actor_id, action, resource_name, created_at)
VALUES (1042, 'DELETE_REPORT', 'monthly_sales_q4', NOW());'''),
        ("sql_subquery", '''SELECT employee_id, first_name, salary
FROM employees
WHERE salary > (
    SELECT AVG(salary)
    FROM employees
    WHERE department_id = 10
)
ORDER BY salary DESC;'''),
        ("sql_case", '''SELECT
    order_id,
    total_amount,
    CASE
        WHEN total_amount >= 500 THEN 'High Value'
        WHEN total_amount >= 100 THEN 'Standard'
        ELSE 'Small'
    END AS order_tier
FROM orders;'''),
        ("sql_star", '''SELECT *
FROM customer_events
WHERE event_date >= '2026-01-01'
ORDER BY event_date DESC;'''),
        ("sql_delete", '''DELETE FROM user_sessions
WHERE expires_at < CURRENT_TIMESTAMP
  AND is_persistent = FALSE;'''),
        ("sql_index", '''CREATE INDEX idx_orders_customer_date
ON orders (customer_id, created_at DESC)
WHERE status <> 'cancelled';'''),
        ("sql_union", '''SELECT email, 'customer' AS source_type
FROM customers
WHERE subscribed = TRUE
UNION ALL
SELECT email, 'newsletter' AS source_type
FROM newsletter_signups;'''),
        ("sql_having", '''SELECT product_id, SUM(quantity) AS units_sold
FROM order_items
GROUP BY product_id
HAVING SUM(quantity) > 100
ORDER BY units_sold DESC;'''),
    ],
    "HTML/CSS": [
        ("html_card", '''<article class="profile-card">
  <img src="avatar.png" alt="User avatar" class="avatar" />
  <h2 class="profile-name">Alex Rivera</h2>
  <p class="profile-role">Data Scientist</p>
  <button type="button" class="btn-primary">Follow</button>
</article>'''),
        ("css_grid", '''.dashboard-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 1.5rem;
  padding: 2rem;
  background-color: #f8fafc;
}'''),
        ("html_form", '''<form action="/subscribe" method="post" class="signup-form">
  <label for="email">Email Address</label>
  <input id="email" name="email" type="email" required placeholder="you@example.com" />
  <button type="submit">Join Newsletter</button>
</form>'''),
        ("css_flex", '''.navbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  height: 64px;
  padding: 0 24px;
  border-bottom: 1px solid #e2e8f0;
}'''),
        ("html_table", '''<table class="metrics-table">
  <thead>
    <tr><th>Model</th><th>Accuracy</th><th>Macro F1</th></tr>
  </thead>
  <tbody>
    <tr><td>LogisticRegression</td><td>96.4%</td><td>0.96</td></tr>
    <tr><td>ComplementNB</td><td>93.1%</td><td>0.93</td></tr>
  </tbody>
</table>'''),
        ("css_button", '''.btn-primary {
  background: linear-gradient(135deg, #2563eb, #1d4ed8);
  color: #ffffff;
  border: none;
  border-radius: 8px;
  padding: 0.65rem 1.25rem;
  font-weight: 600;
  cursor: pointer;
}
.btn-primary:hover {
  opacity: 0.92;
}'''),
        ("html_nav", '''<header>
  <nav aria-label="Main navigation">
    <ul class="nav-links">
      <li><a href="#features">Features</a></li>
      <li><a href="#architecture">Architecture</a></li>
      <li><a href="#docs">Docs</a></li>
    </ul>
  </nav>
</header>'''),
        ("css_media", '''.hero-title {
  font-size: 3rem;
  line-height: 1.15;
  color: #0f172a;
}
@media (max-width: 768px) {
  .hero-title {
    font-size: 2rem;
    text-align: center;
  }
}'''),
        ("html_inline", '''<div style="padding: 16px; background: #fee2e2; color: #991b1b;">
  <h3 style="margin: 0;">Warning</h3>
  <p style="font-size: 14px;">Please configure your API key in settings.</p>
</div>'''),
        ("css_vars", ''':root {
  --color-bg: #f8fafc;
  --color-surface: #ffffff;
  --color-accent: #2563eb;
  --radius-md: 10px;
}
.surface-card {
  background: var(--color-surface);
  border-radius: var(--radius-md);
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
}'''),
        ("html_page", '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>AI Code Explainer</title>
</head>
<body>
  <main><h1>Welcome to AI Code Explainer</h1></main>
</body>
</html>'''),
        ("css_anim", '''@keyframes fadeIn {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}
.fade-card {
  animation: fadeIn 0.35s ease-out forwards;
}'''),
    ],
}

COMMENT_PREFIX = {
    "Python": "#",
    "JavaScript": "//",
    "TypeScript": "//",
    "Java": "//",
    "C++": "//",
    "C": "//",
    "Go": "//",
    "Rust": "//",
    "SQL": "--",
    "HTML/CSS": "/* ",
}


def _comment_line(lang: str, text: str) -> str:
    prefix = COMMENT_PREFIX[lang]
    if lang == "HTML/CSS":
        return f"/* {text} */"
    return f"{prefix} {text}"


def _make_variants(lang: str, archetype_id: str, base_code: str, rng: random.Random) -> list[tuple[str, str]]:
    """Generate 10 realistic style/quality variants per archetype (1,200 total rows)."""
    variants: list[tuple[str, str]] = []

    # 1. Clean baseline
    variants.append(("clean", base_code))

    # 2. Well-documented clean version
    hdr = "\n".join([
        _comment_line(lang, f"Module: {archetype_id}"),
        _comment_line(lang, "Implements core reusable logic with clear control flow."),
    ])
    variants.append(("documented", f"{hdr}\n{base_code}"))

    # 3. Extra explanatory inline header + trailing blank cleanup
    hdr2 = _comment_line(lang, "Verified helper snippet for automated analysis benchmark.")
    variants.append(("annotated", f"{hdr2}\n\n{base_code}\n\n{_comment_line(lang, 'End of snippet')}"))

    # 4. Compact / terse version (minimal blank lines)
    compact = "\n".join(ln for ln in base_code.splitlines() if ln.strip())
    variants.append(("compact", compact))

    # 5. Expanded spacing
    spaced = "\n\n".join(ln for ln in base_code.splitlines())
    variants.append(("spaced", spaced))

    # 6. Long-line smell variant
    extra_note = " " + _comment_line(lang, "verbose_context_" + "x" * rng.randint(90, 125))
    if lang == "HTML/CSS":
        long_code = base_code + "\n" + "<!-- " + "long_layout_note_" * 8 + " -->"
    elif lang == "SQL":
        long_code = base_code + "\n-- " + "detailed_query_audit_note_" * 6
    else:
        lines = base_code.splitlines()
        lines[0] = lines[0] + extra_note
        long_code = "\n".join(lines)
    variants.append(("long_line", long_code))

    # 7. Duplicated line smell variant
    lines = base_code.splitlines()
    dup_block = "\n".join(lines[-3:]) if len(lines) >= 3 else base_code
    variants.append(("duplicated", f"{base_code}\n\n{dup_block}"))

    # 8. Language-specific smell / complexity variant
    if lang == "Python":
        smelly = (
            "def legacy_wrapper(items, acc=[]):\n"
            "    for a in items:\n"
            "        if a is not None:\n"
            "            for b in [a]:\n"
            "                if b:\n"
            "                    try:\n"
            "                        acc.append(b)\n"
            "                    except:\n"
            "                        pass\n"
            "    return acc\n\n" + base_code
        )
        variants.append(("smelly", smelly))
    elif lang == "SQL":
        variants.append(("smelly", "SELECT * FROM staging_events;\n" + base_code))
    elif lang == "HTML/CSS":
        variants.append(("smelly", '<div style="margin:0;color:#111;padding:8px;">\n' + base_code + "\n</div>"))
    else:
        nested = (
            "/* nested check */\n"
            + base_code
            + "\n// duplicate guard\n"
            + base_code.splitlines()[0]
        )
        variants.append(("nested_dup", nested))

    # 9. Light identifier rename (preserves language syntax)
    renamed = base_code.replace("target", "needle").replace("result", "output").replace("items", "entries")
    variants.append(("renamed", renamed))

    # 10. Lower/edge-case variant (syntax error for subset of Python, trimmed for others)
    if lang == "Python" and rng.random() < 0.45:
        broken = base_code.replace(":\n", "\n", 1)
        variants.append(("syntax_broken", broken))
    else:
        commented = "\n".join([
            _comment_line(lang, "Refactored copy for maintainability evaluation"),
            _comment_line(lang, "Review complexity and edge cases before production use"),
            base_code,
        ])
        variants.append(("reviewed", commented))

    return variants


def main() -> int:
    rng = random.Random(42)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    sample_num = 1
    for lang, archetypes in ARCHETYPES.items():
        for archetype_id, base_code in archetypes:
            for variant_name, code in _make_variants(lang, archetype_id, base_code, rng):
                metrics = analyze_static(code, lang)
                features = static_metrics_to_ml_features(metrics)
                quality = compute_rubric_quality_score(metrics)

                row: dict[str, object] = {
                    "sample_id": f"S{sample_num:04d}",
                    "archetype_id": archetype_id,
                    "language": lang,
                    "variant": variant_name,
                    "analysis_depth": metrics.analysis_depth,
                    "code": code,
                    "quality_score": quality,
                }
                row.update(features)
                rows.append(row)
                sample_num += 1

    df = pd.DataFrame(rows)
    out_path = DATA_DIR / "code_dataset.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")

    print(f"Wrote {len(df)} rows to {out_path}")
    print("Rows per language:")
    print(df["language"].value_counts().sort_index().to_string())
    print("\nQuality score summary:")
    print(df["quality_score"].describe().round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

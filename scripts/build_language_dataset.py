"""Reproducibly build the standalone 300-archetype language-detection dataset.

Stage 2B-1 scope:
- Writes ONLY ``data/language_detection_samples.csv`` (10 canonical labels x 30
  distinct archetypes = 300 rows; 10 micro, 12 short, 8 intermediate per class).
- Does NOT touch or merge ``data/code_dataset.csv``.
- Keeps ``tests/fixtures/language_eval_benchmark.json`` strictly frozen and
  asserts ZERO exact normalized overlap with it.
- Keeps unlabeled ``AMBIGUITY_PROBES`` separate from the CSV (never assigned a
  fabricated class label and never included in training rows).
- Performs exact-duplicate checks, near-duplicate similarity audits (SequenceMatcher
  and token Jaccard), Python AST syntax checks, and length-tier bound checks.
"""

from __future__ import annotations

import ast
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, SUPPORTED_LANGUAGES  # noqa: E402

OUTPUT_CSV = DATA_DIR / "language_detection_samples.csv"
BENCHMARK_JSON = PROJECT_ROOT / "tests" / "fixtures" / "language_eval_benchmark.json"
LEGACY_DATASET_CSV = DATA_DIR / "code_dataset.csv"

EXPECTED_TIER_COUNTS: dict[str, int] = {
    "micro": 10,
    "short": 12,
    "intermediate": 8,
}

TIER_BOUNDS: dict[str, tuple[int, int]] = {
    "micro": (1, 40),
    "short": (41, 120),
    "intermediate": (121, 250),
}

COLLISION_WORDS: frozenset[str] = frozenset(
    {
        "number",
        "numbers",
        "string",
        "boolean",
        "result",
        "select",
        "class",
        "list",
        "map",
        "items",
        "value",
        "count",
        "total",
        "data",
        "user",
        "users",
        "id",
        "def_val",
        "fn_name",
    }
)

# Strictly unlabeled ambiguity probes (NEVER written to the CSV or trained on)
AMBIGUITY_PROBES: tuple[str, ...] = (
    "y = 2",
    "total = count + 1",
    "value = data",
    "bar(x, y)",
    "a * b + c",
    "flag = false",
    "items[0]",
    "x == y",
    "name = \"ada\"",
    "return value",
)

# Each entry: (archetype_id, length_tier, style_tag, code)
SAMPLES: dict[str, list[tuple[str, str, str, str]]] = {
    "Python": [
        # micro (10)
        ("py_m01", "micro", "print_basic", 'print("Done")'),
        ("py_m02", "micro", "input_basic", 'city = input("City: ")'),
        ("py_m03", "micro", "def_untyped", "def cube(n): return n ** 3"),
        ("py_m04", "micro", "import_from", "from math import sqrt"),
        ("py_m05", "micro", "comprehension", "evens = [x for x in nums if x % 2 == 0]"),
        ("py_m06", "micro", "lambda", "double = lambda v: v * 2"),
        ("py_m07", "micro", "fstring", 'msg = f"Total: {total:.2f}"'),
        ("py_m08", "micro", "dict_get", 'role = user.get("role", "guest")'),
        ("py_m09", "micro", "for_enum", "for idx, ch in enumerate(word): pass"),
        ("py_m10", "micro", "len_check", "if len(items) == 0: raise ValueError()"),
        # short (12)
        ("py_s01", "short", "untyped_collision", "def sum_numbers(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total"),
        ("py_s02", "short", "untyped_print", 'def greet(name):\n    text = f"Welcome, {name}"\n    print(text)\n    return text'),
        ("py_s03", "short", "elif_branch", "def sign(num):\n    if num > 0:\n        return 1\n    elif num < 0:\n        return -1\n    return 0"),
        ("py_s04", "short", "try_except", "def safe_int(raw):\n    try:\n        return int(raw)\n    except ValueError:\n        return 0"),
        ("py_s05", "short", "with_open", 'def read_lines(path):\n    with open(path, encoding="utf-8") as f:\n        return f.readlines()'),
        ("py_s06", "short", "async_def", "async def load_json(session, url):\n    res = await session.get(url)\n    return await res.json()"),
        ("py_s07", "short", "dict_comp", "scores = {u: len(u) for u in users if u.strip()}"),
        ("py_s08", "short", "tuple_unpack", "def swap_pair(pair):\n    first, second = pair\n    return second, first"),
        ("py_s09", "short", "collision_str", "def clean_string(raw):\n    output = raw.lower().replace(' ', '_')\n    return output"),
        ("py_s10", "short", "collision_select", "def select_even(numbers):\n    return [n for n in numbers if n % 2 == 0]"),
        ("py_s11", "short", "generator", "def countdown(start):\n    while start > 0:\n        yield start\n        start -= 1"),
        ("py_s12", "short", "set_ops", "common = set(left_ids) & set(right_ids)\nprint(sorted(common))"),
        # intermediate (8) — includes 3 distinct embedded SQL/HTML/JS triple-quoted strings
        ("py_i01", "intermediate", "embedded_sql", 'def build_order_query(min_total):\n    query = """\n    SELECT order_id, customer_id\n    FROM orders\n    WHERE status = \'paid\'\n    ORDER BY created_at DESC;\n    """\n    print(min_total)\n    return query.strip()'),
        ("py_i02", "intermediate", "embedded_html", 'def make_banner(title):\n    markup = """\n    <section class="banner">\n      <h1>Status</h1>\n      <p>All services operational.</p>\n    </section>\n    """\n    return markup.replace("Status", title)'),
        ("py_i03", "intermediate", "embedded_js", 'def client_script():\n    code = """\n    function toggleMenu() {\n      const el = document.querySelector("#nav");\n      el.classList.toggle("open");\n    }\n    """\n    return code.strip()'),
        ("py_i04", "intermediate", "class_basic", 'class Counter:\n    def __init__(self, start=0):\n        self.value = start\n\n    def step(self, delta=1):\n        self.value += delta\n        return self.value\n\n    def reset(self):\n        self.value = 0'),
        ("py_i05", "intermediate", "decorator", "def log_calls(fn_name):\n    def wrapper(*args, **kwargs):\n        print(f\"Calling {fn_name.__name__}\")\n        return fn_name(*args, **kwargs)\n    return wrapper"),
        ("py_i06", "intermediate", "typed_mixed", "def clamp_values(values: list[float], low: float, high: float) -> list[float]:\n    clamped = []\n    for v in values:\n        clamped.append(max(low, min(high, v)))\n    return clamped"),
        ("py_i07", "intermediate", "zip_enum", "def pair_totals(names, scores):\n    result = {}\n    for idx, (label, pts) in enumerate(zip(names, scores), start=1):\n        result[f\"{idx}:{label}\"] = pts\n    return result"),
        ("py_i08", "intermediate", "match_case", 'def http_note(code):\n    match code:\n        case 200:\n            return "OK"\n        case 404:\n            return "Missing"\n        case _:\n            return "Other"'),
    ],
    "JavaScript": [
        # micro (10)
        ("js_m01", "micro", "console_log", 'console.log("Ready");'),
        ("js_m02", "micro", "const_arrow", "const square = (x) => x * x;"),
        ("js_m03", "micro", "let_assign", "let count = 0;"),
        ("js_m04", "micro", "var_decl", 'var mode = "dev";'),
        ("js_m05", "micro", "array_map", "const ids = users.map((u) => u.id);"),
        ("js_m06", "micro", "array_filter", "const ok = items.filter(Boolean);"),
        ("js_m07", "micro", "json_parse", "const data = JSON.parse(raw);"),
        ("js_m08", "micro", "spread_copy", "const next = [...list, value];"),
        ("js_m09", "micro", "ternary", 'const tag = ok ? "yes" : "no";'),
        ("js_m10", "micro", "template_str", "const out = `Hi ${user.name}!`;"),
        # short (12)
        ("js_s01", "short", "untyped_fn", "function multiplyPair(a, b) {\n  return a * b;\n}"),
        ("js_s02", "short", "collision_number", "function addNumbers(numberList) {\n  return numberList.reduce((acc, n) => acc + n, 0);\n}"),
        ("js_s03", "short", "try_catch", "try {\n  processData(payload);\n} catch (err) {\n  console.error(err.message);\n}"),
        ("js_s04", "short", "async_fetch", "async function getUser(id) {\n  const res = await fetch(`/api/users/${id}`);\n  return res.json();\n}"),
        ("js_s05", "short", "var_loop", "var total = 0;\nfor (var i = 0; i < items.length; i++) {\n  total += items[i];\n}"),
        ("js_s06", "short", "dom_listener", 'document.getElementById("save").addEventListener("click", () => {\n  console.log("saved");\n});'),
        ("js_s07", "short", "destructure", "function formatUser({ name, role = 'member' }) {\n  return `${name} (${role})`;\n}"),
        ("js_s08", "short", "collision_select", "function selectTop(values, limit) {\n  return values.slice(0, limit);\n}"),
        ("js_s09", "short", "promise_all", "const results = await Promise.all(\n  urls.map((u) => fetch(u).then((r) => r.text()))\n);"),
        ("js_s10", "short", "object_keys", "const entries = Object.entries(scores);\nfor (const [k, v] of entries) console.log(k, v);"),
        ("js_s11", "short", "set_timeout", "const timer = setTimeout(() => {\n  console.log('expired');\n}, 500);"),
        ("js_s12", "short", "nullish", "const timeoutMs = config.timeout ?? 3000;\nconsole.warn('using', timeoutMs);"),
        # intermediate (8)
        ("js_i01", "intermediate", "class_basic", "class Cart {\n  constructor() {\n    this.items = [];\n  }\n  add(item) {\n    this.items.push(item);\n  }\n  size() {\n    return this.items.length;\n  }\n}"),
        ("js_i02", "intermediate", "debounce", "function createDebounce(fn_name, delay) {\n  let timer = null;\n  return (...args) => {\n    clearTimeout(timer);\n    timer = setTimeout(() => fn_name(...args), delay);\n  };\n}"),
        ("js_i03", "intermediate", "group_reduce", "function groupByKey(rows, key) {\n  return rows.reduce((map, row) => {\n    const k = row[key];\n    map[k] = map[k] || [];\n    map[k].push(row);\n    return map;\n  }, {});\n}"),
        ("js_i04", "intermediate", "express_route", 'app.get("/health", async (req, res) => {\n  try {\n    res.status(200).json({ status: "ok", uptime: process.uptime() });\n  } catch (err) {\n    res.status(500).json({ error: err.message });\n  }\n});'),
        ("js_i05", "intermediate", "local_storage", 'function savePrefs(prefs) {\n  const raw = JSON.stringify(prefs);\n  localStorage.setItem("prefs", raw);\n  return JSON.parse(localStorage.getItem("prefs") || "{}");\n}'),
        ("js_i06", "intermediate", "chunk_array", "function chunk(list, size) {\n  const result = [];\n  for (let i = 0; i < list.length; i += size) {\n    result.push(list.slice(i, i + size));\n  }\n  return result;\n}"),
        ("js_i07", "intermediate", "switch_stmt", 'function roleLabel(role) {\n  switch (role) {\n    case "admin":\n      return "Administrator";\n    case "editor":\n      return "Editor";\n    default:\n      return "Viewer";\n  }\n}'),
        ("js_i08", "intermediate", "cjs_module", "const path = require('path');\nfunction joinAssets(dir, file) {\n  return path.join(dir, 'static', file);\n}\nmodule.exports = { joinAssets };"),
    ],
    "TypeScript": [
        # micro (10)
        ("ts_m01", "micro", "typed_string", 'const label: string = "home";'),
        ("ts_m02", "micro", "typed_bool", "let active: boolean = true;"),
        ("ts_m03", "micro", "typed_arr", "const ids: number[] = [1, 2, 3];"),
        ("ts_m04", "micro", "type_status", 'type Status = "idle" | "loading";'),
        ("ts_m05", "micro", "as_const", "const dims = [10, 20] as const;"),
        ("ts_m06", "micro", "record_type", "const ages: Record<string, number> = {};"),
        ("ts_m07", "micro", "readonly_arr", "type Names = ReadonlyArray<string>;"),
        ("ts_m08", "micro", "partial_type", "type Patch = Partial<UserRecord>;"),
        ("ts_m09", "micro", "tuple_type", "type Coord = [number, number];"),
        ("ts_m10", "micro", "non_null", "const el = root.querySelector('a')!;"),
        # short (12)
        ("ts_s01", "short", "typed_arrow", "const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));"),
        ("ts_s02", "short", "interface_basic", "interface Product {\n  id: string;\n  price: number;\n  inStock?: boolean;\n}"),
        ("ts_s03", "short", "generic_fn", "function firstItem<T>(items: T[]): T | undefined {\n  return items[0];\n}"),
        ("ts_s04", "short", "enum_decl", "enum Direction {\n  Up = 1,\n  Down,\n  Left,\n  Right,\n}"),
        ("ts_s05", "short", "union_fn", "function formatId(id: string | number): string {\n  return String(id).trim();\n}"),
        ("ts_s06", "short", "typed_promise", "async function fetchText(url: string): Promise<string> {\n  const r = await fetch(url);\n  return r.text();\n}"),
        ("ts_s07", "short", "type_guard", "function isString(val: unknown): val is string {\n  return typeof val === 'string';\n}"),
        ("ts_s08", "short", "pick_util", "interface Account { id: number; email: string; hash: string; }\ntype PublicAccount = Pick<Account, 'id' | 'email'>;"),
        ("ts_s09", "short", "map_typed", "const lookup = new Map<string, number>();\nlookup.set('alpha', 1);"),
        ("ts_s10", "short", "collision_def", "const def_val: boolean = false;\nfunction getFlag(v?: boolean): boolean {\n  return v ?? def_val;\n}"),
        ("ts_s11", "short", "opt_param", "function greet(name: string, title?: string): string {\n  return title ? `${title} ${name}` : name;\n}"),
        ("ts_s12", "short", "disc_union", "type ApiReply =\n  | { ok: true; data: string }\n  | { ok: false; error: string };"),
        # intermediate (8)
        ("ts_i01", "intermediate", "class_private", "class TokenBucket {\n  private tokens: number;\n  constructor(private readonly maxTokens: number) {\n    this.tokens = maxTokens;\n  }\n  take(): boolean {\n    if (this.tokens <= 0) return false;\n    this.tokens -= 1;\n    return true;\n  }\n}"),
        ("ts_i02", "intermediate", "generic_repo", "interface Repo<T extends { id: string }> {\n  findById(id: string): Promise<T | null>;\n  save(entity: T): Promise<void>;\n}"),
        ("ts_i03", "intermediate", "mapped_type", "type Nullable<T> = { [K in keyof T]: T[K] | null };\ninterface Profile {\n  user: string;\n  score: number;\n}\nconst draft: Nullable<Profile> = { user: null, score: null };"),
        ("ts_i04", "intermediate", "exhaust_switch", "type Shape = { kind: 'circle'; r: number } | { kind: 'sq'; s: number };\nfunction area(s: Shape): number {\n  switch (s.kind) {\n    case 'circle': return Math.PI * s.r * s.r;\n    case 'sq': return s.s * s.s;\n  }\n}"),
        ("ts_i05", "intermediate", "fn_overload", "function parse(raw: string): number;\nfunction parse(raw: string[]): number[];\nfunction parse(raw: string | string[]): number | number[] {\n  return Array.isArray(raw) ? raw.map(Number) : Number(raw);\n}"),
        ("ts_i06", "intermediate", "event_emitter", "type Handler<T> = (payload: T) => void;\nfunction emit<T>(handlers: Handler<T>[], data: T): void {\n  for (const h of handlers) h(data);\n}"),
        ("ts_i07", "intermediate", "config_readonly", "interface AppCfg {\n  readonly host: string;\n  readonly port: number;\n  debug?: boolean;\n}\nconst cfg: AppCfg = { host: 'localhost', port: 8080 };"),
        ("ts_i08", "intermediate", "export_helper", "export function indexBy<T>(rows: T[], keyFn: (row: T) => string): Record<string, T> {\n  const out: Record<string, T> = {};\n  for (const row of rows) out[keyFn(row)] = row;\n  return out;\n}"),
    ],
    "Java": [
        # micro (10)
        ("java_m01", "micro", "println", 'System.out.println("Done");'),
        ("java_m02", "micro", "var_string", 'String title = "Notes";'),
        ("java_m03", "micro", "arraylist", "List<String> names = new ArrayList<>();"),
        ("java_m04", "micro", "hashmap", "Map<String, Long> m = new HashMap<>();"),
        ("java_m05", "micro", "import_util", "import java.util.Optional;"),
        ("java_m06", "micro", "final_const", "private static final int MAX = 100;"),
        ("java_m07", "micro", "string_builder", "StringBuilder sb = new StringBuilder();"),
        ("java_m08", "micro", "scanner", "Scanner sc = new Scanner(System.in);"),
        ("java_m09", "micro", "stream_filter", "xs.stream().filter(n -> n > 0).count();"),
        ("java_m10", "micro", "boolean_flag", "boolean ok = Boolean.parseBoolean(s);"),
        # short (12)
        ("java_s01", "short", "standalone_method", "public String fullName(String first, String last) {\n    return first.trim() + \" \" + last.trim();\n}"),
        ("java_s02", "short", "try_catch", "try {\n    return Integer.parseInt(raw);\n} catch (NumberFormatException ex) {\n    return -1;\n}"),
        ("java_s03", "short", "enhanced_for", "int total = 0;\nfor (int number : numbers) {\n    total += number;\n}\nSystem.out.println(total);"),
        ("java_s04", "short", "record_decl", "public record Coordinate(double lat, double lon) {\n    public boolean isOrigin() { return lat == 0 && lon == 0; }\n}"),
        ("java_s05", "short", "stream_map", "List<String> upper = items.stream()\n    .map(String::toUpperCase)\n    .toList();"),
        ("java_s06", "short", "override_method", "@Override\npublic String toString() {\n    return \"User{id=\" + id + \"}\";\n}"),
        ("java_s07", "short", "optional_use", "Optional<String> found = Optional.ofNullable(raw);\nString result = found.orElse(\"unknown\");"),
        ("java_s08", "short", "switch_expr", 'String label = switch (code) {\n    case 200 -> "OK";\n    case 404 -> "Not Found";\n    default -> "Error";\n};'),
        ("java_s09", "short", "equals_check", "boolean same = Objects.equals(expected, actual);\nif (!same) System.out.println(\"Mismatch\");"),
        ("java_s10", "short", "try_resources", "try (BufferedReader br = Files.newBufferedReader(path)) {\n    return br.readLine();\n}"),
        ("java_s11", "short", "enum_simple", "public enum Priority {\n    LOW, MEDIUM, HIGH;\n    public boolean urgent() { return this == HIGH; }\n}"),
        ("java_s12", "short", "string_join", 'String csv = String.join(",", users);\nSystem.out.println("Users: " + csv);'),
        # intermediate (8)
        ("java_i01", "intermediate", "class_ctor", "public class Ledger {\n    private int balance;\n    public Ledger(int initial) {\n        this.balance = initial;\n    }\n    public void credit(int amount) {\n        if (amount > 0) balance += amount;\n    }\n}"),
        ("java_i02", "intermediate", "interface_impl", "public interface Validator<T> {\n    boolean isValid(T value);\n}\nclass NonEmpty implements Validator<String> {\n    public boolean isValid(String v) {\n        return v != null && !v.isBlank();\n    }\n}"),
        ("java_i03", "intermediate", "map_counting", "public Map<String, Integer> countWords(String[] words) {\n    Map<String, Integer> map = new HashMap<>();\n    for (String w : words) {\n        map.put(w, map.getOrDefault(w, 0) + 1);\n    }\n    return map;\n}"),
        ("java_i04", "intermediate", "stream_group", "Map<Integer, List<String>> byLen = items.stream()\n    .filter(Objects::nonNull)\n    .collect(Collectors.groupingBy(String::length));\nSystem.out.println(byLen);"),
        ("java_i05", "intermediate", "thread_run", "ExecutorService pool = Executors.newFixedThreadPool(2);\npool.submit(() -> System.out.println(\"worker task\"));\npool.shutdown();"),
        ("java_i06", "intermediate", "custom_exc", "public class AppException extends RuntimeException {\n    private final int status;\n    public AppException(int status, String msg) {\n        super(msg);\n        this.status = status;\n    }\n}"),
        ("java_i07", "intermediate", "comparator", "List<String> sorted = new ArrayList<>(users);\nsorted.sort(Comparator.comparingInt(String::length).thenComparing(String::compareTo));\nSystem.out.println(sorted);"),
        ("java_i08", "intermediate", "generic_pair", "public class Pair<A, B> {\n    private final A first;\n    private final B second;\n    public Pair(A first, B second) { this.first = first; this.second = second; }\n    public A getFirst() { return first; }\n}"),
    ],
    "C": [
        # micro (10)
        ("c_m01", "micro", "include_stdio", "#include <stdio.h>"),
        ("c_m02", "micro", "scanf_basic", 'scanf("%d", &value);'),
        ("c_m03", "micro", "malloc_basic", "int *buf = malloc(n * sizeof(int));"),
        ("c_m04", "micro", "puts_call", 'puts("Finished");'),
        ("c_m05", "micro", "define_macro", "#define BUFFER_SIZE 256"),
        ("c_m06", "micro", "free_null", "free(ptr); ptr = NULL;"),
        ("c_m07", "micro", "strlen_call", "size_t len = strlen(text);"),
        ("c_m08", "micro", "char_array", 'char msg[32] = "ready";'),
        ("c_m09", "micro", "fopen_call", 'FILE *fp = fopen("data.txt", "r");'),
        ("c_m10", "micro", "memset_call", "memset(arr, 0, sizeof(arr));"),
        # short (12)
        ("c_s01", "short", "pointer_swap", "void swap_ints(int *left, int *right) {\n    int temp = *left;\n    *left = *right;\n    *right = temp;\n}"),
        ("c_s02", "short", "for_sum_printf", 'int sum = 0;\nfor (int i = 0; i < count; i++) {\n    sum += arr[i];\n}\nprintf("Sum=%d\\n", sum);'),
        ("c_s03", "short", "string_copy", "size_t my_strlen(const char *s) {\n    size_t n = 0;\n    while (s[n] != '\\0') n++;\n    return n;\n}"),
        ("c_s04", "short", "struct_point", "struct Point {\n    double x;\n    double y;\n};\ndouble manhattan(struct Point p) { return p.x + p.y; }"),
        ("c_s05", "short", "argc_argv", 'int main(int argc, char **argv) {\n    if (argc < 2) return 1;\n    printf("%s\\n", argv[1]);\n    return 0;\n}'),
        ("c_s06", "short", "fgets_stdin", 'char line[128];\nif (fgets(line, sizeof(line), stdin) != NULL) {\n    puts(line);\n}'),
        ("c_s07", "short", "enum_c", "enum State { IDLE = 0, RUNNING = 1, STOPPED = 2 };\nenum State current = IDLE;"),
        ("c_s08", "short", "realloc_guard", "int *grown = realloc(data, new_cap * sizeof(int));\nif (!grown) {\n    free(data);\n    return NULL;\n}"),
        ("c_s09", "short", "strcmp_branch", 'if (strcmp(flag, "--help") == 0) {\n    puts("Usage: app [options]");\n    return 0;\n}'),
        ("c_s10", "short", "switch_c", "switch (op) {\n    case '+': return a + b;\n    case '-': return a - b;\n    default: return 0;\n}"),
        ("c_s11", "short", "bitwise", "unsigned int mask = (1U << bit);\nunsigned int result = flags & ~mask;"),
        ("c_s12", "short", "typedef_cb", "typedef int (*cmp_fn)(const void *, const void *);\nstatic int cmp_int(const void *a, const void *b) { return 0; }"),
        # intermediate (8)
        ("c_i01", "intermediate", "file_read_loop", '#include <stdio.h>\nint count_newlines(const char *path) {\n    FILE *fp = fopen(path, "r");\n    if (!fp) return -1;\n    int ch, lines = 0;\n    while ((ch = fgetc(fp)) != EOF) {\n        if (ch == \'\\n\') lines++;\n    }\n    fclose(fp);\n    return lines;\n}'),
        ("c_i02", "intermediate", "array_reverse", "void reverse_array(int *items, size_t n) {\n    size_t i = 0, j = n ? n - 1 : 0;\n    while (i < j) {\n        int tmp = items[i];\n        items[i++] = items[j];\n        items[j--] = tmp;\n    }\n}"),
        ("c_i03", "intermediate", "calloc_struct", "#include <stdlib.h>\ntypedef struct {\n    int id;\n    double balance;\n} Account;\nAccount *new_account(int id) {\n    Account *acc = calloc(1, sizeof(Account));\n    if (acc) acc->id = id;\n    return acc;\n}"),
        ("c_i04", "intermediate", "macro_clamp", "#include <stddef.h>\n#define CLAMP(v, lo, hi) ((v) < (lo) ? (lo) : ((v) > (hi) ? (hi) : (v)))\nint sanitize_number(int n) {\n    return CLAMP(n, 0, 100);\n}"),
        ("c_i05", "intermediate", "memcpy_buf", "#include <string.h>\nint copy_packet(char *dst, size_t cap, const char *src, size_t len) {\n    if (len >= cap) return -1;\n    memcpy(dst, src, len);\n    dst[len] = '\\0';\n    return 0;\n}"),
        ("c_i06", "intermediate", "linked_len", "struct Node {\n    int value;\n    struct Node *next;\n};\nsize_t list_length(const struct Node *head) {\n    size_t count = 0;\n    for (; head != NULL; head = head->next) count++;\n    return count;\n}"),
        ("c_i07", "intermediate", "fprintf_err", '#include <stdio.h>\nvoid report_error(const char *msg, int code) {\n    fprintf(stderr, "ERR(%d): %s\\n", code, msg ? msg : "unknown");\n    fflush(stderr);\n}'),
        ("c_i08", "intermediate", "qsort_use", "#include <stdlib.h>\nint cmp_asc(const void *a, const void *b) {\n    int x = *(const int *)a, y = *(const int *)b;\n    return (x > y) - (x < y);\n}\nvoid sort_nums(int *arr, size_t n) { qsort(arr, n, sizeof(int), cmp_asc); }"),
    ],
    "C++": [
        # micro (10)
        ("cpp_m01", "micro", "include_iostream", "#include <iostream>"),
        ("cpp_m02", "micro", "cin_read", "std::cin >> count;"),
        ("cpp_m03", "micro", "auto_lambda", "auto sq = [](int x) { return x * x; };"),
        ("cpp_m04", "micro", "unique_ptr", "auto p = std::make_unique<Widget>();"),
        ("cpp_m05", "micro", "constexpr_val", "constexpr double PI = 3.14159265;"),
        ("cpp_m06", "micro", "namespace_std", "using namespace std;"),
        ("cpp_m07", "micro", "string_view", "std::string_view sv = raw;"),
        ("cpp_m08", "micro", "optional_cpp", "std::optional<int> res = std::nullopt;"),
        ("cpp_m09", "micro", "cout_val", 'cout << "sum=" << total << endl;'),
        ("cpp_m10", "micro", "pair_make", "auto kv = std::make_pair(id, score);"),
        # short (12)
        ("cpp_s01", "short", "template_no_std", "template<typename T>\nT clamp_min(T value, T floor) {\n    return value < floor ? floor : value;\n}"),
        ("cpp_s02", "short", "main_cout", '#include <iostream>\nint main() {\n    int x = 7;\n    std::cout << x * x << "\\n";\n    return 0;\n}'),
        ("cpp_s03", "short", "range_for_ref", 'for (const auto& item : items) {\n    std::cout << item << " ";\n}'),
        ("cpp_s04", "short", "class_no_std", "class Box {\npublic:\n    explicit Box(int w) : w_(w) {}\n    int width() const { return w_; }\nprivate:\n    int w_;\n};"),
        ("cpp_s05", "short", "unordered_map", "std::unordered_map<std::string, int> counts;\nfor (const auto& key : keys) ++counts[key];"),
        ("cpp_s06", "short", "smart_ptr_fn", "auto node = std::make_shared<Node>(42);\nstd::cout << node.use_count() << '\\n';"),
        ("cpp_s07", "short", "struct_binding", "auto [first, second] = std::make_pair(1, 2);\nstd::cout << first + second;"),
        ("cpp_s08", "short", "nullptr_ref", "void reset(int* ptr) noexcept {\n    if (ptr != nullptr) {\n        *ptr = 0;\n    }\n}"),
        ("cpp_s09", "short", "sort_lambda", "std::sort(nums.begin(), nums.end(), [](int a, int b) {\n    return a > b;\n});"),
        ("cpp_s10", "short", "fstream_read", '#include <fstream>\nstd::ifstream in("input.txt");\nstd::string line;\nstd::getline(in, line);'),
        ("cpp_s11", "short", "exception_cpp", 'if (divisor == 0) {\n    throw std::invalid_argument("division by zero");\n}'),
        ("cpp_s12", "short", "enum_class", "enum class Mode : uint8_t {\n    Fast,\n    Safe,\n    Debug\n};"),
        # intermediate (8)
        ("cpp_i01", "intermediate", "template_class", "template<typename T>\nclass Stack {\n    std::vector<T> buf_;\npublic:\n    void push(const T& v) { buf_.push_back(v); }\n    bool empty() const noexcept { return buf_.empty(); }\n};"),
        ("cpp_i02", "intermediate", "raii_guard", "class ScopeFlag {\n    bool& flag_;\npublic:\n    explicit ScopeFlag(bool& f) : flag_(f) { flag_ = true; }\n    ~ScopeFlag() { flag_ = false; }\n};"),
        ("cpp_i03", "intermediate", "virtual_poly", "struct Shape {\n    virtual ~Shape() = default;\n    virtual double area() const = 0;\n};\nstruct Rect : Shape {\n    double w, h;\n    double area() const override { return w * h; }\n};"),
        ("cpp_i04", "intermediate", "algo_accum", '#include <numeric>\ndouble mean_value(const std::vector<double>& data) {\n    if (data.empty()) return 0.0;\n    double total = std::accumulate(data.begin(), data.end(), 0.0);\n    return total / data.size();\n}'),
        ("cpp_i05", "intermediate", "mutex_lock", "#include <mutex>\nclass Counter {\n    mutable std::mutex mtx_;\n    int count_ = 0;\npublic:\n    void inc() {\n        std::lock_guard<std::mutex> lock(mtx_);\n        ++count_;\n    }\n};"),
        ("cpp_i06", "intermediate", "optional_parse", "#include <optional>\nstd::optional<int> find_index(const std::vector<int>& values, int target) {\n    for (size_t i = 0; i < values.size(); ++i) {\n        if (values[i] == target) return static_cast<int>(i);\n    }\n    return std::nullopt;\n}"),
        ("cpp_i07", "intermediate", "namespace_fn", "namespace mathx {\nconstexpr int abs_val(int n) noexcept {\n    return n < 0 ? -n : n;\n}\nbool is_even(int n) noexcept { return abs_val(n) % 2 == 0; }\n}"),
        ("cpp_i08", "intermediate", "cin_main", '#include <iostream>\n#include <string>\nint main() {\n    std::string user;\n    std::getline(std::cin, user);\n    std::cout << "Hello, " << user << std::endl;\n    return 0;\n}'),
    ],
    "Go": [
        # micro (10)
        ("go_m01", "micro", "fmt_printf", 'fmt.Printf("n=%d\\n", count)'),
        ("go_m02", "micro", "short_var", "result := len(items)"),
        ("go_m03", "micro", "make_map", "seen := make(map[string]bool)"),
        ("go_m04", "micro", "make_slice", "buf := make([]byte, 0, 64)"),
        ("go_m05", "micro", "go_routine", "go handleClient(conn)"),
        ("go_m06", "micro", "defer_close", "defer resp.Body.Close()"),
        ("go_m07", "micro", "chan_make", "ch := make(chan int, 8)"),
        ("go_m08", "micro", "append_slice", "users = append(users, name)"),
        ("go_m09", "micro", "package_main", "package main"),
        ("go_m10", "micro", "err_check", "if err != nil { return err }"),
        # short (12)
        ("go_s01", "short", "func_no_pkg", "func multiply(x, y int) int {\n    return x * y\n}"),
        ("go_s02", "short", "multi_return", "func divMod(a, b int) (int, int) {\n    return a / b, a % b\n}"),
        ("go_s03", "short", "range_loop", "total := 0\nfor _, number := range numbers {\n    total += number\n}"),
        ("go_s04", "short", "struct_tag", 'type User struct {\n    ID   int    `json:"id"`\n    Name string `json:"name"`\n}'),
        ("go_s05", "short", "method_recv", "func (s *Stack) Push(val int) {\n    s.data = append(s.data, val)\n}"),
        ("go_s06", "short", "switch_go", 'switch status {\ncase 200:\n    return "ok"\ndefault:\n    return "err"\n}'),
        ("go_s07", "short", "goroutine_fn", "done := make(chan struct{})\ngo func() {\n    defer close(done)\n    work()\n}()"),
        ("go_s08", "short", "map_ok", 'val, ok := lookup["key"]\nif !ok {\n    val = "default"\n}'),
        ("go_s09", "short", "select_chan", "select {\ncase v := <-ch:\n    fmt.Println(v)\ndefault:\n    fmt.Println(\"empty\")\n}"),
        ("go_s10", "short", "strings_join", 'joined := strings.Join(items, ",")\nfmt.Println("CSV:", joined)'),
        ("go_s11", "short", "error_wrap", 'if port <= 0 {\n    return fmt.Errorf("invalid port: %d", port)\n}'),
        ("go_s12", "short", "init_slice", "scores := []int{10, 20, 30}\nfmt.Println(scores[0], len(scores))"),
        # intermediate (8)
        ("go_i01", "intermediate", "http_handler", 'func healthHandler(w http.ResponseWriter, r *http.Request) {\n    w.Header().Set("Content-Type", "application/json")\n    w.WriteHeader(http.StatusOK)\n    _, _ = w.Write([]byte(`{"ok":true}`))\n}'),
        ("go_i02", "intermediate", "interface_go", "type Store interface {\n    Get(key string) (string, bool)\n    Set(key, value string)\n}\nfunc FetchOrDefault(s Store, k, fallback string) string {\n    if v, ok := s.Get(k); ok {\n        return v\n    }\n    return fallback\n}"),
        ("go_i03", "intermediate", "filter_generic", "func Filter[T any](items []T, keep func(T) bool) []T {\n    out := make([]T, 0, len(items))\n    for _, v := range items {\n        if keep(v) {\n            out = append(out, v)\n        }\n    }\n    return out\n}"),
        ("go_i04", "intermediate", "waitgroup", "var wg sync.WaitGroup\nfor _, url := range urls {\n    wg.Add(1)\n    go func(target string) {\n        defer wg.Done()\n        fetch(target)\n    }(url)\n}\nwg.Wait()"),
        ("go_i05", "intermediate", "json_unmarshal", "func decodeUser(raw []byte) (User, error) {\n    var u User\n    if err := json.Unmarshal(raw, &u); err != nil {\n        return User{}, err\n    }\n    return u, nil\n}"),
        ("go_i06", "intermediate", "context_timeout", "func runWithTimeout(parent context.Context, d time.Duration) error {\n    ctx, cancel := context.WithTimeout(parent, d)\n    defer cancel()\n    <-ctx.Done()\n    return ctx.Err()\n}"),
        ("go_i07", "intermediate", "pkg_math", "package mathkit\n\nfunc Average(values []float64) float64 {\n    if len(values) == 0 {\n        return 0\n    }\n    sum := 0.0\n    for _, v := range values {\n        sum += v\n    }\n    return sum / float64(len(values))\n}"),
        ("go_i08", "intermediate", "dedup_slice", "func Unique(list []string) []string {\n    seen := map[string]bool{}\n    res := []string{}\n    for _, s := range list {\n        if !seen[s] {\n            seen[s] = true\n            res = append(res, s)\n        }\n    }\n    return res\n}"),
    ],
    "Rust": [
        # micro (10)
        ("rs_m01", "micro", "println_macro", 'println!("Done");'),
        ("rs_m02", "micro", "eprintln_macro", 'eprintln!("error: {}", msg);'),
        ("rs_m03", "micro", "vec_macro", "let items = vec![1, 2, 3, 4];"),
        ("rs_m04", "micro", "let_mut", "let mut count: usize = 0;"),
        ("rs_m05", "micro", "string_from", 'let s = String::from("rust");'),
        ("rs_m06", "micro", "unwrap_or", "let val = opt.unwrap_or(0);"),
        ("rs_m07", "micro", "use_std", "use std::collections::BTreeMap;"),
        ("rs_m08", "micro", "ok_return", "Ok(total * 2)"),
        ("rs_m09", "micro", "format_macro", 'let tag = format!("id-{}", id);'),
        ("rs_m10", "micro", "assert_eq", "assert_eq!(square(3), 9);"),
        # short (12)
        ("rs_s01", "short", "fn_no_pub", "fn add_pair(left: i32, right: i32) -> i32 {\n    left + right\n}"),
        ("rs_s02", "short", "match_option", "match user_age {\n    Some(age) if age >= 18 => true,\n    _ => false,\n}"),
        ("rs_s03", "short", "iter_map_collect", "let doubled: Vec<i32> = numbers.iter().map(|n| n * 2).collect();"),
        ("rs_s04", "short", "struct_derive", "#[derive(Debug, Clone)]\nstruct Point {\n    x: f64,\n    y: f64,\n}"),
        ("rs_s05", "short", "result_qmark", "fn read_config(path: &str) -> std::io::Result<String> {\n    let text = std::fs::read_to_string(path)?;\n    Ok(text)\n}"),
        ("rs_s06", "short", "if_let", 'if let Some(name) = maybe_name {\n    println!("Hi, {}", name);\n}'),
        ("rs_s07", "short", "closure_filter", "let positive: Vec<i32> = values\n    .into_iter()\n    .filter(|&v| v > 0)\n    .collect();"),
        ("rs_s08", "short", "enum_rs", "enum Msg {\n    Quit,\n    Move { x: i32, y: i32 },\n    Text(String),\n}"),
        ("rs_s09", "short", "impl_basic", "impl Counter {\n    fn new() -> Self {\n        Self { count: 0 }\n    }\n}"),
        ("rs_s10", "short", "slice_pattern", "match slice {\n    [head, ..] => Some(*head),\n    [] => None,\n}"),
        ("rs_s11", "short", "str_split", "let parts: Vec<&str> = line.trim().split(',').collect();\nprintln!(\"{}\", parts.len());"),
        ("rs_s12", "short", "for_range_rs", "let mut sum = 0;\nfor i in 1..=10 {\n    sum += i;\n}\nprintln!(\"{}\", sum);"),
        # intermediate (8)
        ("rs_i01", "intermediate", "impl_methods", "struct Bucket {\n    items: Vec<i32>,\n}\nimpl Bucket {\n    fn push_pos(&mut self, n: i32) {\n        if n > 0 {\n            self.items.push(n);\n        }\n    }\n    fn sum(&self) -> i32 {\n        self.items.iter().sum()\n    }\n}"),
        ("rs_i02", "intermediate", "trait_impl", "trait Describe {\n    fn summary(&self) -> String;\n}\nimpl Describe for User {\n    fn summary(&self) -> String {\n        format!(\"{} (#{})\", self.name, self.id)\n    }\n}"),
        ("rs_i03", "intermediate", "parse_result", "fn parse_positive(raw: &str) -> Result<u32, String> {\n    let n: i32 = raw.trim().parse().map_err(|e| format!(\"{e}\"))?;\n    if n > 0 { Ok(n as u32) } else { Err(\"must be > 0\".into()) }\n}"),
        ("rs_i04", "intermediate", "entry_api", "use std::collections::HashMap;\nfn tally(words: &[&str]) -> HashMap<String, usize> {\n    let mut map = HashMap::new();\n    for &w in words {\n        *map.entry(w.to_string()).or_insert(0) += 1;\n    }\n    map\n}"),
        ("rs_i05", "intermediate", "generic_trait", "fn largest<T: PartialOrd + Copy>(list: &[T]) -> Option<T> {\n    let mut best = *list.first()?;\n    for &item in &list[1..] {\n        if item > best { best = item; }\n    }\n    Some(best)\n}"),
        ("rs_i06", "intermediate", "lifetime_fn", "fn longer<'a>(left: &'a str, right: &'a str) -> &'a str {\n    if left.len() >= right.len() {\n        left\n    } else {\n        right\n    }\n}"),
        ("rs_i07", "intermediate", "match_enum", 'fn label(code: u16) -> &\'static str {\n    match code {\n        200..=299 => "success",\n        400..=499 => "client_error",\n        500..=599 => "server_error",\n        _ => "other",\n    }\n}'),
        ("rs_i08", "intermediate", "unit_test_mod", "#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn checks_sum() {\n        let total: i32 = [1, 2, 3].iter().sum();\n        assert_eq!(total, 6);\n    }\n}"),
    ],
    "SQL": [
        # micro (10)
        ("sql_m01", "micro", "lower_select", "select * from orders limit 10;"),
        ("sql_m02", "micro", "upper_count", "SELECT COUNT(*) FROM invoices;"),
        ("sql_m03", "micro", "lower_delete", "delete from sessions where id = 9;"),
        ("sql_m04", "micro", "lower_update", "update users set active = false;"),
        ("sql_m05", "micro", "distinct_col", "SELECT DISTINCT country FROM buyers;"),
        ("sql_m06", "micro", "drop_table", "DROP TABLE IF EXISTS temp_logs;"),
        ("sql_m07", "micro", "truncate", "TRUNCATE TABLE audit_staging;"),
        ("sql_m08", "micro", "create_index", "CREATE INDEX idx_user ON logs(id);"),
        ("sql_m09", "micro", "lower_insert", "insert into tags (name) values ('go');"),
        ("sql_m10", "micro", "show_max", "SELECT MAX(price) FROM catalog;"),
        # short (12)
        ("sql_s01", "short", "lower_where", "select id, title\nfrom articles\nwhere published = true\norder by created_at desc;"),
        ("sql_s02", "short", "join_upper", "SELECT u.name, o.total\nFROM users u\nINNER JOIN orders o ON o.user_id = u.id;"),
        ("sql_s03", "short", "group_lower", "select category, avg(price) as avg_price\nfrom items\ngroup by category\nhaving count(*) >= 3;"),
        ("sql_s04", "short", "insert_multi", "INSERT INTO roles (name, level)\nVALUES ('viewer', 1), ('editor', 2), ('admin', 3);"),
        ("sql_s05", "short", "update_where", "UPDATE subscriptions\nSET status = 'expired'\nWHERE expires_at < CURRENT_DATE;"),
        ("sql_s06", "short", "create_tbl_short", "CREATE TABLE notes (\n    id INT PRIMARY KEY,\n    body TEXT NOT NULL\n);"),
        ("sql_s07", "short", "alter_table", "ALTER TABLE customers\nADD COLUMN phone VARCHAR(20) DEFAULT '';"),
        ("sql_s08", "short", "subquery_in", "SELECT name FROM employees\nWHERE dept_id IN (SELECT id FROM depts WHERE active = 1);"),
        ("sql_s09", "short", "between_query", "select order_id, amount from payments\nwhere amount between 50 and 200;"),
        ("sql_s10", "short", "like_query", "SELECT email FROM contacts\nWHERE email LIKE '%@example.com'\nLIMIT 25;"),
        ("sql_s11", "short", "coalesce_fn", "SELECT id, COALESCE(nickname, full_name, 'anon') AS display_name\nFROM profiles;"),
        ("sql_s12", "short", "union_query", "SELECT email FROM staff\nUNION\nSELECT email FROM contractors;"),
        # intermediate (8)
        ("sql_i01", "intermediate", "cte_lower", "with paid_orders as (\n    select user_id, sum(amount) as spent\n    from orders\n    where status = 'paid'\n    group by user_id\n)\nselect u.email, p.spent\nfrom users u\njoin paid_orders p on p.user_id = u.id;"),
        ("sql_i02", "intermediate", "window_rank", "SELECT\n    region,\n    rep_name,\n    revenue,\n    RANK() OVER (PARTITION BY region ORDER BY revenue DESC) AS rnk\nFROM sales_summary\nWHERE fiscal_year = 2026;"),
        ("sql_i03", "intermediate", "case_when", "SELECT\n    account_id,\n    CASE\n        WHEN balance >= 10000 THEN 'platinum'\n        WHEN balance >= 1000 THEN 'gold'\n        ELSE 'standard'\n    END AS tier\nFROM accounts;"),
        ("sql_i04", "intermediate", "create_schema", "CREATE TABLE shipments (\n    shipment_id BIGINT PRIMARY KEY,\n    order_id BIGINT NOT NULL REFERENCES orders(id),\n    carrier VARCHAR(40) NOT NULL,\n    shipped_at TIMESTAMP,\n    status VARCHAR(20) DEFAULT 'pending'\n);"),
        ("sql_i05", "intermediate", "left_join_null", "SELECT c.id, c.company_name\nFROM customers c\nLEFT JOIN orders o\n    ON o.customer_id = c.id\n    AND o.created_at >= '2026-01-01'\nWHERE o.id IS NULL\nORDER BY c.company_name ASC;"),
        ("sql_i06", "intermediate", "lag_window", "SELECT\n    day,\n    active_users,\n    active_users - LAG(active_users) OVER (ORDER BY day) AS delta_users\nFROM daily_metrics\nWHERE day >= CURRENT_DATE - INTERVAL '30 days';"),
        ("sql_i07", "intermediate", "view_ddl", "CREATE VIEW active_members AS\nSELECT m.id, m.email, p.plan_name\nFROM members m\nINNER JOIN plans p ON p.id = m.plan_id\nWHERE m.cancelled_at IS NULL\n  AND m.verified = TRUE;"),
        ("sql_i08", "intermediate", "upsert_pg", "INSERT INTO feature_flags (flag_key, enabled, updated_at)\nVALUES ('dark_mode', TRUE, NOW())\nON CONFLICT (flag_key)\nDO UPDATE SET enabled = EXCLUDED.enabled, updated_at = NOW();"),
    ],
    "HTML/CSS": [
        # micro (10): 5 HTML-only, 5 CSS-only
        ("web_m01", "micro", "html_only", '<a href="/home">Dashboard</a>'),
        ("web_m02", "micro", "html_only", '<img src="logo.png" alt="Logo">'),
        ("web_m03", "micro", "html_only", "<ul><li>One</li><li>Two</li></ul>"),
        ("web_m04", "micro", "html_only", '<input type="email" required>'),
        ("web_m05", "micro", "html_only", "<footer><small>© 2026</small></footer>"),
        ("web_m06", "micro", "css_only", "h1 { font-size: 2rem; margin: 0; }"),
        ("web_m07", "micro", "css_only", ".muted { color: #64748b; }"),
        ("web_m08", "micro", "css_only", "#hero { min-height: 60vh; }"),
        ("web_m09", "micro", "css_only", "a:hover { text-decoration: underline; }"),
        ("web_m10", "micro", "css_only", "img { max-width: 100%; height: auto; }"),
        # short (12): 6 HTML-only, 4 CSS-only, 2 mixed
        ("web_s01", "short", "html_only", '<nav aria-label="Main">\n  <a href="/">Home</a>\n  <a href="/docs">Docs</a>\n</nav>'),
        ("web_s02", "short", "html_only", '<label for="pwd">Password</label>\n<input id="pwd" type="password" minlength="8">'),
        ("web_s03", "short", "html_only", "<table>\n  <thead><tr><th>Item</th><th>Qty</th></tr></thead>\n  <tbody><tr><td>Pen</td><td>4</td></tr></tbody>\n</table>"),
        ("web_s04", "short", "html_only", '<figure>\n  <img src="chart.svg" alt="Sales chart">\n  <figcaption>Q4 Revenue</figcaption>\n</figure>'),
        ("web_s05", "short", "html_only", '<select name="role">\n  <option value="user">User</option>\n  <option value="admin">Admin</option>\n</select>'),
        ("web_s06", "short", "html_only", '<details>\n  <summary>Read more</summary>\n  <p>Extra technical details here.</p>\n</details>'),
        ("web_s07", "short", "css_only", ".grid {\n  display: grid;\n  grid-template-columns: repeat(3, 1fr);\n  gap: 1rem;\n}"),
        ("web_s08", "short", "css_only", ".pill {\n  display: inline-block;\n  border-radius: 999px;\n  padding: 0.2rem 0.6rem;\n}"),
        ("web_s09", "short", "css_only", ":root {\n  --brand: #2563eb;\n  --surface: #f8fafc;\n}\nbody { background: var(--surface); }"),
        ("web_s10", "short", "css_only", "@media (max-width: 640px) {\n  .sidebar { display: none; }\n  .content { width: 100%; }\n}"),
        ("web_s11", "short", "mixed", '<style>.alert { color: #991b1b; font-weight: 600; }</style>\n<div class="alert">Check input</div>'),
        ("web_s12", "short", "mixed", '<style>.row { display: flex; gap: 8px; }</style>\n<div class="row"><span>A</span><span>B</span></div>'),
        # intermediate (8): 3 HTML-only, 2 CSS-only, 3 mixed
        ("web_i01", "intermediate", "html_only", '<form action="/signup" method="post">\n  <fieldset>\n    <legend>Sign Up</legend>\n    <input type="text" name="user" required>\n    <input type="email" name="email">\n    <button type="submit">Join</button>\n  </fieldset>\n</form>'),
        ("web_i02", "intermediate", "html_only", '<article class="post">\n  <header>\n    <h2>Release Notes</h2>\n    <time datetime="2026-12-21">Dec 21, 2026</time>\n  </header>\n  <p>Improved latency and added export support.</p>\n  <a href="/notes">Full changelog</a>\n</article>'),
        ("web_i03", "intermediate", "html_only", '<main id="app">\n  <aside class="menu">\n    <ul>\n      <li><a href="#overview">Overview</a></li>\n      <li><a href="#metrics">Metrics</a></li>\n      <li><a href="#settings">Settings</a></li>\n    </ul>\n  </aside>\n</main>'),
        ("web_i04", "intermediate", "css_only", "@keyframes pulse {\n  0% { opacity: 0.6; transform: scale(0.98); }\n  50% { opacity: 1; transform: scale(1.0); }\n  100% { opacity: 0.6; transform: scale(0.98); }\n}\n.badge-live {\n  animation: pulse 2s ease-in-out infinite;\n  border-radius: 6px;\n}"),
        ("web_i05", "intermediate", "css_only", ".modal-backdrop {\n  position: fixed;\n  inset: 0;\n  display: flex;\n  align-items: center;\n  justify-content: center;\n  background: rgba(15, 23, 42, 0.55);\n  z-index: 50;\n}"),
        ("web_i06", "intermediate", "mixed", '<style>\n  .chip { padding: 4px 10px; border: 1px solid #cbd5e1; }\n  .chip.on { background: #dbeafe; color: #1e40af; }\n</style>\n<div class="tags">\n  <span class="chip on">Python</span>\n  <span class="chip">SQL</span>\n</div>'),
        ("web_i07", "intermediate", "mixed", '<style>\n  .kpi { background: #ffffff; border-radius: 10px; padding: 14px; }\n  .kpi strong { font-size: 1.4rem; color: #0f172a; }\n</style>\n<section class="kpi">\n  <span>Requests</span>\n  <strong>1,240</strong>\n</section>'),
        ("web_i08", "intermediate", "mixed", '<style>\n  .skip { position: absolute; left: -9999px; }\n  .skip:focus { left: 12px; top: 12px; background: #fff; }\n</style>\n<a class="skip" href="#main-content">Skip navigation</a>\n<main id="main-content"><h1>Home</h1></main>'),
    ],
}


def normalize_code(code: str) -> str:
    return "\n".join(
        line.rstrip() for line in code.replace("\r\n", "\n").replace("\r", "\n").strip().splitlines()
    )


def code_tokens(code: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code.lower()))


def find_near_duplicates(
    rows: list[dict[str, Any]],
    seq_threshold: float = 0.78,
    jaccard_threshold: float = 0.75,
) -> list[dict[str, Any]]:
    """Audit pairwise near-duplicate similarity across ALL samples (within and cross-class)."""
    flagged: list[dict[str, Any]] = []
    norms = [normalize_code(r["code"]) for r in rows]
    tok_sets = [code_tokens(r["code"]) for r in rows]

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            seq_ratio = difflib.SequenceMatcher(None, norms[i], norms[j]).ratio()
            ti, tj = tok_sets[i], tok_sets[j]
            union = ti | tj
            jaccard = (len(ti & tj) / len(union)) if union else 0.0
            if seq_ratio >= seq_threshold or jaccard >= jaccard_threshold:
                flagged.append(
                    {
                        "id_a": rows[i]["archetype_id"],
                        "lang_a": rows[i]["language"],
                        "id_b": rows[j]["archetype_id"],
                        "lang_b": rows[j]["language"],
                        "seq_ratio": round(seq_ratio, 3),
                        "token_jaccard": round(jaccard, 3),
                    }
                )
    return flagged


def build_rows() -> list[dict[str, Any]]:
    canonical = set(SUPPORTED_LANGUAGES)
    if set(SAMPLES.keys()) != canonical:
        raise ValueError(f"SAMPLES keys must match SUPPORTED_LANGUAGES exactly: {sorted(canonical)}")

    rows: list[dict[str, Any]] = []
    sample_idx = 1
    seen_ids: set[str] = set()

    for lang in SUPPORTED_LANGUAGES:
        tier_counter: Counter[str] = Counter()
        for archetype_id, tier, style_tag, raw_code in SAMPLES[lang]:
            code = raw_code.strip("\n")
            if archetype_id in seen_ids:
                raise ValueError(f"Duplicate archetype_id: {archetype_id}")
            seen_ids.add(archetype_id)

            if tier not in TIER_BOUNDS:
                raise ValueError(f"Invalid tier {tier!r} for {archetype_id}")
            lo, hi = TIER_BOUNDS[tier]
            char_count = len(code)
            if not (lo <= char_count <= hi):
                raise ValueError(
                    f"{archetype_id} ({lang}/{tier}) has {char_count} chars, expected [{lo}, {hi}]."
                )

            if lang == "Python":
                ast.parse(code)

            toks = code_tokens(code)
            has_collision = bool(toks & COLLISION_WORDS)

            rows.append(
                {
                    "sample_id": f"LD{sample_idx:03d}",
                    "archetype_id": archetype_id,
                    "language": lang,
                    "length_tier": tier,
                    "char_count": char_count,
                    "line_count": len(code.splitlines()),
                    "style_tag": style_tag,
                    "has_collision_id": has_collision,
                    "code": code,
                }
            )
            tier_counter[tier] += 1
            sample_idx += 1

        if dict(tier_counter) != EXPECTED_TIER_COUNTS:
            raise ValueError(
                f"{lang} tier counts {dict(tier_counter)} != expected {EXPECTED_TIER_COUNTS}"
            )

    return rows


def main() -> int:
    rows = build_rows()
    df = pd.DataFrame(rows)

    # Exact normalized duplicate check
    norms = [normalize_code(c) for c in df["code"].tolist()]
    exact_dupes = len(norms) - len(set(norms))
    if exact_dupes:
        raise RuntimeError(f"Found {exact_dupes} exact normalized duplicates in generated dataset.")

    # Check frozen held-out OOD benchmark overlap
    bench = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    bench_norms = {normalize_code(str(item["code"])) for item in bench}
    bench_overlaps = [
        r["archetype_id"] for r in rows if normalize_code(r["code"]) in bench_norms
    ]
    if bench_overlaps:
        raise RuntimeError(f"Overlap with frozen OOD benchmark: {bench_overlaps}")

    # Check legacy CSV overlap (informational only — NEVER merged!)
    legacy_df = pd.read_csv(LEGACY_DATASET_CSV)
    legacy_norms = {normalize_code(str(c)) for c in legacy_df["code"].tolist()}
    legacy_overlaps = [
        r["archetype_id"] for r in rows if normalize_code(r["code"]) in legacy_norms
    ]

    near_dupes = find_near_duplicates(rows)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print(f"Wrote {len(df)} standalone rows to {OUTPUT_CSV}")
    print("\nCounts by language x length_tier:")
    print(pd.crosstab(df["language"], df["length_tier"])[["micro", "short", "intermediate"]].to_string())
    print("\nHTML/CSS style breakdown:")
    print(df[df["language"] == "HTML/CSS"]["style_tag"].value_counts().to_string())
    print(f"\nRows containing >=1 collision word: {int(df['has_collision_id'].sum())}/{len(df)}")
    print(f"Unlabeled AMBIGUITY_PROBES (NOT written to CSV): {len(AMBIGUITY_PROBES)}")
    print(f"Exact normalized duplicates      : {exact_dupes}")
    print(f"OOD benchmark exact overlaps     : {len(bench_overlaps)}")
    print(f"Legacy code_dataset.csv overlaps : {len(legacy_overlaps)}")
    print(f"Near-duplicates (seq>=0.78 or jaccard>=0.75): {len(near_dupes)}")
    for pair in near_dupes[:15]:
        print("  ", pair)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

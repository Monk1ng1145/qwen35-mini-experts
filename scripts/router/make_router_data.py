#!/usr/bin/env python3
# Generate synthetic router SFT data for the math/code multi-expert demo.
import json, os, random, urllib.request, re

OUT = r"C:\Users\Administrator\Desktop\pod_work\router"
os.makedirs(OUT, exist_ok=True)
HDR = {'User-Agent': 'Mozilla/5.0'}

SYSTEM = (
    "You are the router of a small multi-expert system. There are two experts:\n"
    "- math: arithmetic, algebra, geometry, probability, proofs, word problems, formula derivation.\n"
    "- code: programming, debugging, algorithms, complexity analysis, API/library usage, writing or fixing code.\n"
    "Given the user's question, decide which expert(s) to call and output ONLY a JSON object, no markdown, with keys:\n"
    '  "route": one of "math", "code", "mixed", "fallback"\n'
    '  "tasks": ordered list of {"expert":"math"|"code","goal":"..."} to execute\n'
    '  "verify": "answer" for math, "sandbox" for code/mixed, "none" for fallback\n'
    '  "confidence": number between 0 and 1\n'
    "Rules: pure math -> route math, one math task, verify answer. Pure coding -> route code, one code task, verify sandbox. "
    "If solving requires BOTH mathematical derivation/formula AND writing/running code -> route mixed, tasks [math then code], verify sandbox. "
    "General chat, knowledge questions, translation, writing, opinions, or anything unrelated -> route fallback, tasks [], verify none."
)

GOAL = {
    "math": "solve the mathematical problem step by step and give the final answer",
    "code": "write and test the required Python code",
    "mixed_math": "derive the formula or algorithm specification mathematically",
    "mixed_code": "implement and verify the solution with Python code",
}

def answer_obj(route, conf=0.98):
    if route == "math":
        return {"route": "math", "tasks": [{"expert": "math", "goal": GOAL["math"]}], "verify": "answer", "confidence": conf}
    if route == "code":
        return {"route": "code", "tasks": [{"expert": "code", "goal": GOAL["code"]}], "verify": "sandbox", "confidence": conf}
    if route == "mixed":
        return {"route": "mixed", "tasks": [{"expert": "math", "goal": GOAL["mixed_math"]}, {"expert": "code", "goal": GOAL["mixed_code"]}], "verify": "sandbox", "confidence": conf}
    return {"route": "fallback", "tasks": [], "verify": "none", "confidence": conf}

def load_gsm(file, limit=2000, seed=7):
    path = os.path.join(r"C:\Users\Administrator\Desktop\pod_work\data", file)
    if not os.path.exists(path):
        url = "https://cdn.jsdelivr.net/gh/openai/grade-school-math@master/grade_school_math/data/" + file
        data = urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=60).read()
        open(path, 'wb').write(data)
    rows = [json.loads(l)['question'].strip() for l in open(path, encoding='utf-8') if l.strip()]
    random.Random(seed).shuffle(rows)
    return rows[:limit]

rng = random.Random(42)
train, dev, test = [], [], []

def add(split, q, route, conf=0.98):
    rec = {"query": q.strip(), "route": route, "answer": json.dumps(answer_obj(route, conf), ensure_ascii=False)}
    split.append(rec)

# ---------------- math queries ----------------
gsm_train = load_gsm("train.jsonl", 1800)
gsm_test = load_gsm("test.jsonl", 300, seed=99)
math_prefixes = ["", "Solve: ", "请解答：", "Help me with this math problem: ", "Calculate: ", "求一下：", "How do I solve: ", "A math question: "]
math_suffixes = ["", "\nPlease show your steps and give the final answer.", " 请给出过程。", "\nGive the exact answer.", "（只给数学结果）"]
for i, q in enumerate(gsm_train):
    s = rng.choice(math_prefixes) + q + rng.choice(math_suffixes)
    add(train, s, "math")
# synthetic arithmetic/word problems
for i in range(700):
    a, b, c = rng.randint(2, 50), rng.randint(2, 30), rng.randint(1, 100)
    kind = rng.randrange(8)
    if kind == 0: q = f"What is {a} + {b} * {c}?"
    elif kind == 1: q = f"Solve for x: {a}x + {b} = {a*c}."
    elif kind == 2: q = f"一个长方形的长是 {a} 厘米，宽是 {b} 厘米，面积是多少？"
    elif kind == 3: q = f"求 {a} 和 {b} 的最大公约数。"
    elif kind == 4: q = f"What is the probability of getting at least one head when tossing a fair coin {b} times?"
    elif kind == 5: q = f"Find the sum of the first {b} positive integers."
    elif kind == 6: q = f"If a train travels {a*b} km in {b} hours, what is its average speed?"
    else: q = f"计算定积分 ∫_0^{b} {a}x dx 的值。"
    add(train, q, "math")

# ---------------- code queries ----------------
code_tasks = [
    "reverse a string", "check whether a number is prime", "compute the factorial of n", "find the greatest common divisor of two numbers",
    "sort a list of integers using merge sort", "binary search in a sorted array", "implement a stack with push and pop", "implement a queue using two stacks",
    "count the frequency of each word in a sentence", "find the longest common prefix of a list of strings", "merge two sorted lists", "detect a cycle in a linked list",
    "compute the Fibonacci numbers up to n", "remove duplicates from a list while keeping order", "find the maximum subarray sum", "check if two strings are anagrams",
    "reverse a linked list", "implement a simple LRU cache", "parse a CSV file and compute column averages", "write a function to validate an email address",
    "find the k-th largest element in an array", "implement breadth-first search on a graph", "implement depth-first search on a tree", "compute the n-th power of a matrix",
    "write a function to flatten a nested list", "find all pairs that sum to a target", "rotate an array to the right by k positions", "find the first non-repeating character in a string",
    "convert a Roman numeral to an integer", "implement a basic calculator using a stack", "find the shortest path in an unweighted graph", "check if a string is a palindrome",
    "implement a function to group anagrams together", "write a CLI script to read JSON and pretty-print it", "debug a function with an off-by-one error in a loop",
    "write a Python function to retry a request with exponential backoff", "implement a thread-safe counter using a lock", "write a regex to extract all URLs from text",
    "compute the dot product of two vectors", "transpose a matrix in place", "multiply two matrices using NumPy", "find the median of two sorted arrays",
    "implement a trie for autocomplete", "write a function to serialize and deserialize a binary tree", "use pandas to group a CSV by category and sum values",
    "write a script to rename files in a folder", "implement a custom exception class", "write a generator that yields prime numbers", "compare two dictionaries and return differing keys",
    "parse a YAML file and modify a nested key", "implement a rate limiter with a sliding window", "write a function to find the LCA of two nodes in a tree",
    "calculate the running average of a stream of numbers", "implement a simple event emitter in Python", "write unit tests for a function using pytest",
    "optimize this nested loop to O(n) using a hash map", "fix the import error in this Python module", "explain why this Python function raises a KeyError",
    "what is the time complexity of binary search?", "what is the difference between a list and a tuple in Python?", "how do I read a large CSV file in chunks with pandas?",
    "how to install a package with pip without caching?", "how do I sort a list of dictionaries by a key?", "how can I use multiprocessing to speed up CPU-bound tasks?",
]
code_prefixes = ["", "Please write Python code to ", "Write a Python program to ", "用 Python 实现：", "帮我写代码：", "Implement ", "How do I ", "Debug this: "]
for i in range(1600):
    t = rng.choice(code_tasks)
    if t.startswith(("what is", "how do I", "how to", "how can", "explain", "optimize", "fix ")):
        q = t
        if "Python" not in q and rng.random() < 0.5: q = q + " (Python)"
    else:
        q = rng.choice(code_prefixes) + t + rng.choice([".", " in Python.", "，要求代码可运行。", " and include a quick test.", "（给出代码和简单解释）"])
    add(train, q, "code")

# code debugging / API snippets
debug_prompts = [
    "我写了一段 Python 代码报错 IndexError: list index out of range，帮我看看怎么修。",
    "这个函数返回的结果不对：def add(a, b): return a - b，怎么改？", "My Python loop is O(n^2); can you optimize it with a hash map?",
    "Write a pytest test for a function that reverses a string.", "How do I read only the first 100 rows of a pandas DataFrame?",
    "Why does my asyncio task never finish? Here is the code: await asyncio.sleep(0) inside a loop.", "How do I fix ModuleNotFoundError: No module named 'requests'?",
    "Write a Python function to check if a binary tree is balanced and explain its complexity.", "Implement an LRU cache in Python with O(1) get and put.",
    "用 Python 写一个脚本，读取 data.csv 并输出每列的非空数量。", "写一个带重试的 requests.get 函数，遇到超时重试三次。",
    "如何用 NumPy 把二维数组归一化到 0 到 1？", "请帮我 review 下面这段 Python 代码并指出 bug：for i in range(len(a)): print(a[i+1])",
    "What is the difference between deepcopy and shallow copy in Python?", "How do I convert a list of strings to a single comma-separated string?",
]
for i in range(250):
    add(train, rng.choice(debug_prompts), "code")

# ---------------- mixed queries ----------------
def mixed_q(kind, a, b):
    if kind == 0: return f"Write a Python program to compute the sum of the first {b} positive integers; derive the formula first."
    if kind == 1: return f"先用数学推导出 {a} 的平方和公式，再写 Python 程序计算 n=100 时的值。"
    if kind == 2: return f"Use the definition of expected value to compute the expected sum of two fair dice, then write code to verify it by enumeration."
    if kind == 3: return f"Derive the formula for the area of a circle of radius {a}, then write a Python function area(r) and test it."
    if kind == 4: return f"Find all primes below {b} mathematically (sieve idea), then implement an efficient Python function count_primes(n)."
    if kind == 5: return f"一个等差数列首项为 {a}、公差为 {rng.randint(1,9)}，先用公式求前 {b} 项和，再写 Python 代码算出来。"
    if kind == 6: return f"Explain the math behind compound interest A=P(1+r)^t, and write a Python function to compute it for P={a}, r=0.05, t={b}."
    if kind == 7: return f"Prove that the sum of angles in a triangle is 180 degrees, then write a small Python simulation to verify it on random triangles."
    if kind == 8: return f"Compute the dot product of two vectors mathematically, then implement a Python function dot(a,b) and test it on [1,2,3] and [4,5,6]."
    if kind == 9: return f"用数学方法求出两数最大公约数的欧几里得算法步骤，再用 Python 写 gcd(a,b) 函数。"
    if kind == 10: return f"A savings account grows by 3% per year. Derive the formula for the amount after {b} years on {a} dollars, then write code to print each year's balance."
    return f"Calculate the integral of x^2 from 0 to {b} analytically, then write Python code to approximate it with the trapezoid rule and compare."

for i in range(950):
    a, b = rng.randint(2, 80), rng.randint(2, 40)
    add(train, mixed_q(i % 12, a, b), "mixed")

# ---------------- fallback queries ----------------
fallback_qs = [
    "你好", "Hello!", "你是谁？", "今天天气怎么样？", "给我讲个笑话。", "写一首关于秋天的五言诗。", "What is the capital of France?", "Who won the 2022 World Cup?",
    "帮我写一封给朋友的生日祝福邮件。", "Translate 'Good morning, my friend' into French.", "把这句话翻译成英文：今天天气真好。", "给我推荐几本好看的小说。", "我有点难过，陪我聊聊天吧。",
    "红烧肉怎么做才好吃？", "Explain the history of the Great Wall in simple terms.", "What's the meaning of life?", "写一段产品文案，介绍一款保温杯。", "给我取一个好听的公司名字。",
    "How do I improve my English speaking skills?", "Summarize the plot of Romeo and Juliet in three sentences.", "今天有什么好看的电影推荐？", "Why is the sky blue?", "Tell me a fun fact about space.",
    "写一副春节对联。", "How do you say 'thank you' in Japanese?", "Give me a recipe for tomato and egg stir-fry.", "What should I eat for dinner?", "帮我润色下面这段话，让它更正式。",
    "Are you a human or a robot?", "What is the weather in Beijing today?", "推荐一个周末去的好玩地方。", "Tell me a bedtime story about a rabbit.", "How do I get to the nearest subway station?",
    "What's the difference between basketball and football?", "给我起一个英文名字。", "Write a short poem about the sea.", "How can I be happier?", "你好呀，在干嘛？",
    "Who is the president of the United States?", "What is 1+1? (just kidding, tell me a funny answer)", "Describe a sunset in two sentences.", "What's your favorite movie?",
    "帮我把这句话翻译成日语：谢谢你的帮助。", "What does 'serendipity' mean?", "推荐一些适合初学者的吉他曲目。", "How do I cook rice in a rice cooker?", "给我一个旅行打包清单。",
]
for i in range(520):
    add(train, rng.choice(fallback_qs), "fallback")

# More diverse general / chit-chat / translation / writing fallback queries
fb_extra = []
countries = ["France", "Japan", "Brazil", "Egypt", "Canada", "Australia", "Italy", "India", "Mexico", "Germany",
             "Spain", "Thailand", "Russia", "Turkey", "Kenya", "Peru", "Norway", "Greece", "Vietnam", "Argentina"]
for c in countries:
    fb_extra.append(f"What is the capital of {c}?")
    fb_extra.append(f"Tell me one interesting fact about {c}.")
phrases = ["Good morning", "Thank you very much", "See you tomorrow", "I love reading books", "The weather is nice today",
           "Where is the train station?", "How much does this cost?", "Happy birthday!", "I am a little tired", "Nice to meet you",
           "Please help me", "What time is it now?", "This food is delicious", "I will come back soon", "Can you speak English?",
           "今天天气真好", "谢谢你的帮助", "祝你生日快乐", "我想去旅行", "这本书很有意思"]
langs = ["French", "Japanese", "Spanish", "German", "Chinese"]
for p in phrases:
    for l in rng.sample(langs, 3):
        fb_extra.append(f"Translate '{p}' into {l}.")
topics = ["autumn", "the sea", "a cat", "my hometown", "friendship", "a rainy day", "the moon", "a cup of tea", "a journey", "spring",
          "winter morning", "a small village", "music", "a dream", "a letter to my future self", "tea culture", "a starry night", "running", "a quiet library", "a mountain"]
for t in topics:
    fb_extra.append(f"Write a short poem about {t}.")
    fb_extra.append(f"写一段 100 字左右的短文，描写{t}相关的中文题材：{t}。")
advice = ["How can I sleep better?", "How do I make new friends?", "What should I do when I feel stressed?", "How can I save money as a student?",
          "How do I learn to cook?", "Give me tips for staying focused.", "How can I be more confident?", "What's a good way to start exercising?",
          "How do I apologize to a friend?", "What's a good morning routine?", "How can I improve my handwriting?", "How do I plan a weekend trip?",
          "How can I stop procrastinating?", "What's a healthy breakfast?", "How do I make my room look nicer?"]
for a in advice:
    fb_extra.append(a)
    fb_extra.append(f"Could you give me some advice: {a.lower()}")
smalltalk = ["你好呀", "在吗？", "早上好！", "晚上好", "晚安", "你是谁？", "你是机器人吗？", "你会说中文吗？", "聊聊今天发生的事吧", "我有点无聊，陪我聊聊天。",
             "今天心情不错", "我今天有点累", "你喜欢什么颜色？", "你最喜欢哪个季节？", "周末你有什么推荐吗？", "给我讲个冷笑话吧", "给我出一个脑筋急转弯。",
             "你觉得学习难吗？", "安化有什么好玩的？", "你会做饭吗？"]
fb_extra.extend(smalltalk)
more_fb = ["红绕肉怎么做？", "番茄炒蛋怎么做好吃？", "推荐一部好看的电影。", "推荐一本最近在读的书。", "给我推荐几首适合跑步听的歌。",
           "What's a good gift for a friend's birthday?", "How do I cook pasta?", "What is photosynthesis?", "Why do leaves change color in autumn?",
           "Explain gravity to a five-year-old.", "What is the difference between weather and climate?", "Who painted the Mona Lisa?",
           "What is the Great Wall of China?", "When was the internet invented?", "How do planes fly?", "What is the largest ocean on Earth?",
           "What is a good name for a small tea shop?", "给我取一个好听的英文名。", "帮我写一句生日祝福语。", "写一个简短的自我介绍。",
           "What's a fun fact about elephants?", "Tell me a riddle.", "What's the meaning of 'serendipity'?", "How do you spell 'necessary'?",
           "翻成英文：请慢一点说。", "翻成中文：Where there is a will, there is a way.", "Translate 'I miss you' into Japanese.",
           "What should I watch tonight?", "Any good podcast recommendations?", "What's the best way to brew tea?", "How do I tie a tie?",
           "What's a simple dinner recipe?", "Write a short thank-you note to a teacher.", "Write a two-line slogan for a coffee shop."]
fb_extra.extend(more_fb)
for q in fb_extra:
    add(train, q, "fallback")

# ---------------- dev (200) & test (50) ----------------
dev_math = load_gsm("test.jsonl", 200, seed=123)
for q in dev_math[:75]: add(dev, ("Solve: " if rng.random()<0.5 else "") + q, "math")
for i in range(55):
    a,b = rng.randint(2,60), rng.randint(2,20)
    s = rng.choice(["What is ", "Calculate ", "求 ", "Compute the value of "]) + f"{a} * {b} + {a}" + rng.choice(["?", "。", " please."])
    add(dev, s, "math")
for i in range(55):
    t = rng.choice(code_tasks); add(dev, rng.choice(["Write Python code to ", "用 Python 写一个函数来 ", "Implement a Python solution for "]) + t + ".", "code")
for i in range(25):
    add(dev, mixed_q(rng.randrange(12), rng.randint(3,40), rng.randint(3,20)), "mixed")
for i in range(25):
    add(dev, rng.choice(fallback_qs), "fallback")

# Handcrafted held-out test 50: 20 math, 15 code, 10 mixed, 5 fallback
test_math = [
    "A book costs 12 yuan and a pen costs 3 yuan. How much do 4 books and 5 pens cost in total?",
    "If 3x - 7 = 20, what is x?", "What is the area of a triangle with base 10 and height 6?", "Find the sum of the first 20 even positive integers.",
    "A bag has 3 red and 5 blue balls. What is the probability of drawing a red ball?", "Simplify (2x + 3)(x - 4).", "What is the greatest common divisor of 48 and 18?",
    "If a car travels 180 km in 2.5 hours, what is its speed?", "Compute 15% of 240.", "How many diagonals does an octagon have?",
    "Solve the quadratic equation x^2 - 5x + 6 = 0.", "What is the value of sin(30°) + cos(60°)?", "The average of 4 numbers is 15; three of them are 10, 12, 18. What is the fourth?",
    "小明有 5 个苹果，又买了 7 个，一共多少个？", "求边长为 6 的正方形的面积。", "一件商品原价 200 元，打八折后是多少元？", "一个数的 3 倍加 4 等于 19，这个数是多少？",
    "Find the derivative of f(x) = x^3 + 2x.", "Compute the integral of 2x from 0 to 3.", "A train leaves at 8:30 and arrives at 11:00. How long is the trip in minutes?",
]
test_code = [
    "Write a Python function to check if a string is a palindrome.", "Implement binary search on a sorted list in Python.", "Write a Python function that returns the factorial of n using recursion.",
    "Write a Python function to count vowels in a string.", "How do I reverse a list in place in Python?", "Write a Python function to find the maximum element in a list without using max().",
    "Implement a function that merges two sorted lists into one sorted list.", "Write Python code to read a text file and count the number of lines.", "Why does my Python code raise TypeError: 'NoneType' object is not subscriptable?",
    "Write a Python function to check whether a number is prime.", "Implement a stack class with push, pop, and peek methods in Python.", "How do I remove duplicates from a list while preserving order in Python?",
    "Write a Python script that prints the first 10 Fibonacci numbers.", "Implement quicksort in Python.", "请用 Python 写一个函数，把十进制整数转换成二进制字符串。",
]
test_mixed = [
    "Derive the formula for the sum of the first n odd numbers, then write Python code to verify it for n=10.", "Use math to compute the probability of rolling a sum of 7 with two dice, then write Python code to simulate 10000 rolls and compare.",
    "Find the formula for the nth term of the arithmetic sequence 3, 7, 11, ... and then implement a Python function to print the first n terms.", "先用数学推导梯形面积公式，再写一个 Python 函数计算上底 4、下底 6、高 5 的面积。",
    "Use the Pythagorean theorem to find the hypotenuse for legs 3 and 4, then write Python code to compute it for arbitrary legs a and b.", "Derive the number of subsets of a set with n elements, then write a Python function that lists all subsets for n<=4.",
    "Compute the expected value of a fair six-sided die mathematically, then write Python code to estimate it by simulation.", "Write a Python program that calculates compound interest; first derive the formula clearly.",
    "Solve the system of equations 2x + y = 8, x - y = 1, then write Python code using NumPy to solve general 2x2 systems.", "先用数学方法算出 1 到 100 的和，再写 Python 程序验证结果。",
]
test_fallback = [
    "给我推荐一首好听的歌。", "What is the tallest mountain in the world?", "帮我写一句鼓励自己的话。", "Tell me a joke about programmers.", "Translate 'How are you?' into Chinese.",
]
for q in test_math: add(test, q, "math", 0.99)
for q in test_code: add(test, q, "code", 0.99)
for q in test_mixed: add(test, q, "mixed", 0.98)
for q in test_fallback: add(test, q, "fallback", 0.99)

# dedupe train by query, dev by query, and remove dev/test queries from train
seen = set()
clean = []
for r in train:
    if r['query'] not in seen:
        seen.add(r['query']); clean.append(r)
train = clean
leak = set(r['query'] for r in dev) | set(r['query'] for r in test)
train = [r for r in train if r['query'] not in leak]
dev = [r for r in dev if r['query'] not in set(x['query'] for x in test)]

def dump(name, rows):
    with open(os.path.join(OUT, name), 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(name, len(rows))

dump('router_train.jsonl', train)
dump('router_dev.jsonl', dev)
dump('router_test50.jsonl', test)
import collections
print('train routes', collections.Counter(r['route'] for r in train))
print('dev routes', collections.Counter(r['route'] for r in dev))
print('test routes', collections.Counter(r['route'] for r in test))
print('sample train:', train[0])
print('sample test:', test[0])

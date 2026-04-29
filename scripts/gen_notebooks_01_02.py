#!/usr/bin/env python3
"""Generate notebooks 01_python_basics and 02_functions_scope programmatically."""
import json
from pathlib import Path

def md(source):
    lines = source if isinstance(source, list) else source.split("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}

def code(source):
    lines = source if isinstance(source, list) else source.split("\n")
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}

def make_metadata():
    return {
        "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
        "language_info": {"codemirror_mode": {"name": "ipython", "version": 3}, "file_extension": ".py",
            "mimetype": "text/x-python", "name": "python", "nbformat_minor": 4,
            "pygments_lexer": "ipython3", "version": "3.10.20"},
    }

def build_01():
    cells = []
    cells.append(md(["# 模块一：Python 编程核心（上）\n","\n","## 01 Python 基础语法与数据结构\n","\n","本 notebook 覆盖知识点 1.1–1.4，是深度学习编程的基石。\n","\n","### 学习目标\n","\n","完成本 notebook 后，你将能够：\n","\n","- 使用 Python 基本语法：变量、数据类型、运算符、字符串格式化\n","- 编写控制流：条件判断、循环、列表推导式\n","- 操作列表、元组：CRUD、切片、解包\n","- 操作字典与集合：键值操作、集合运算、可变与不可变类型\n","\n","> **训练技巧 T1-1**：用 Jupyter 逐 cell 实验！每学一个知识点，立刻在新的 cell 中写代码验证。不要只是「看懂」，要「跑通」。\n"]))

    # KP 1.1
    cells.append(md(["---\n","\n","## 知识点 1.1：基本语法\n","\n","Python 是一门动态类型语言，变量无需声明类型即可使用。\n"]))
    cells.append(md(["### 变量与数据类型\n","\n","| 类型 | 关键字 | 示例 |\n","|------|--------|------|\n","| 整数 | `int` | `42` |\n","| 浮点数 | `float` | `3.14` |\n","| 字符串 | `str` | `'hello'` |\n","| 布尔值 | `bool` | `True` |\n"]))
    cells.append(code(["# Variables and data types\n","x = 42              # int\n","y = 3.14            # float\n","name = '深度学习'    # str\n","flag = True          # bool\n","\n","print(f\"x = {x}, type = {type(x).__name__}\")\n","print(f\"y = {y}, type = {type(y).__name__}\")\n","print(f\"name = {name}, type = {type(name).__name__}\")\n","print(f\"flag = {flag}, type = {type(flag).__name__}\")\n","\n","x = 'now a string'\n","print(f\"\\nx is now: {x}, type = {type(x).__name__}\")\n"]))
    cells.append(md(["### 类型转换\n"]))
    cells.append(code(["# Type conversion\n","num_str = '100'\n","num_int = int(num_str)\n","print(f\"int('{num_str}') = {num_int}\")\n","print(f\"float(42) = {float(42)}\")\n","print(f\"int(3.9) = {int(3.9)}  # Truncation, not rounding\")\n","print(f\"bool(0) = {bool(0)}, bool(1) = {bool(1)}, bool(-1) = {bool(-1)}\")\n","print(f\"bool('') = {bool('')}, bool('hello') = {bool('hello')}\")\n"]))
    cells.append(md(["### 运算符\n"]))
    cells.append(code(["# Arithmetic operators\n","a, b = 17, 5\n","print(f\"{a} + {b} = {a + b}\")\n","print(f\"{a} - {b} = {a - b}\")\n","print(f\"{a} * {b} = {a * b}\")\n","print(f\"{a} / {b} = {a / b}\")\n","print(f\"{a} // {b} = {a // b}\")\n","print(f\"{a} % {b} = {a % b}\")\n","print(f\"{a} ** {b} = {a ** b}\")\n"]))
    cells.append(code(["# Comparison and logical operators\n","x, y = 10, 20\n","print(f\"{x} == {y}: {x == y}\")\n","print(f\"{x} != {y}: {x != y}\")\n","print(f\"{x} < {y}: {x < y}\")\n","print(f\"{x} >= {y}: {x >= y}\")\n","print(f\"(x < 15) and (y > 15): {(x < 15) and (y > 15)}\")\n","print(f\"(x > 15) or (y > 15): {(x > 15) or (y > 15)}\")\n","print(f\"not (x > 15): {not (x > 15)}\")\n"]))
    cells.append(md(["### 字符串格式化\n","\n","**f-string**（Python 3.6+）是最推荐的方式：\n"]))
    cells.append(code(["# String formatting\n","name = 'PyTorch'\n","version = 2.1\n","print(f\"{name} version {version}\")\n","pi = 3.14159265\n","print(f\"Pi: {pi:.2f}\")\n","print(f\"Pi: {pi:.4f}\")\n","print(f\"{'center':^20}\")\n","print(f\"{42:08d}\")\n","print(\"{} version {}\".format(name, version))\n","print(\"%s version %.1f\" % (name, version))\n"]))
    cells.append(code(["# Useful string methods\n","s = '  Hello, Deep Learning!  '\n","print(f\"Original: '{s}'\")\n","print(f\"strip():   '{s.strip()}'\")\n","print(f\"upper():   '{s.upper()}'\")\n","print(f\"lower():   '{s.lower()}'\")\n","print(f\"replace(): '{s.replace('Deep', 'Machine')}'\")\n","print(f\"split():   {s.split(',')}\")\n","for i, ch in enumerate('ABC'):\n","    print(f\"  s[{i}] = {ch}\")\n"]))

    # KP 1.2
    cells.append(md(["---\n","\n","## 知识点 1.2：控制流\n","\n","控制流决定程序的执行路径。条件判断让程序「做选择」，循环让程序「重复执行」。\n"]))
    cells.append(md(["### 条件判断：if-elif-else\n"]))
    cells.append(code(["# if-elif-else\n","loss = 0.05\n","if loss < 0.01:\n","    print(\"Excellent: model has converged well\")\n","elif loss < 0.1:\n","    print(\"Good: model is learning, consider more epochs\")\n","else:\n","    print(\"Need improvement: try adjusting learning rate\")\n","\n","status = 'converged' if loss < 0.01 else 'training'\n","print(f\"Status: {status}\")\n"]))
    cells.append(md(["### for 循环\n"]))
    cells.append(code(["# for loop with range, enumerate, zip\n","print(\"Epoch loop:\")\n","for epoch in range(1, 6):\n","    print(f\"  Epoch {epoch}/5\")\n","\n","layers = ['conv1', 'conv2', 'fc1', 'fc2']\n","print(\"\\nNetwork layers:\")\n","for i, layer in enumerate(layers):\n","    print(f\"  Layer {i}: {layer}\")\n","\n","names = ['train', 'val', 'test']\n","sizes = [50000, 10000, 10000]\n","print(\"\\nDataset splits:\")\n","for name, size in zip(names, sizes):\n","    print(f\"  {name}: {size} samples\")\n"]))
    cells.append(md(["### while 循环\n"]))
    cells.append(code(["# while loop: early stopping\n","loss = 1.0\n","epoch = 0\n","patience = 3\n","best_loss = float('inf')\n","wait = 0\n","\n","while wait < patience:\n","    epoch += 1\n","    loss *= 0.5\n","    print(f\"Epoch {epoch}: loss = {loss:.4f}\")\n","    if loss < best_loss:\n","        best_loss = loss\n","        wait = 0\n","    else:\n","        wait += 1\n","\n","print(f\"\\nTraining stopped at epoch {epoch}, best loss = {best_loss:.4f}\")\n"]))
    cells.append(md(["### break 与 continue\n"]))
    cells.append(code(["# break and continue\n","for i in range(10):\n","    if i == 5:\n","        print(f\"Breaking at i={i}\")\n","        break\n","    print(f\"  i={i}\")\n","\n","print(\"\\nSkipping odd numbers:\")\n","for i in range(6):\n","    if i % 2 == 1:\n","        continue\n","    print(f\"  i={i} (even)\")\n"]))
    cells.append(md(["### 列表推导式\n","\n","$$[f(x) \\\\text{ for } x \\\\text{ in iterable if condition}]$$\n"]))
    cells.append(code(["# List comprehensions\n","squares = [x**2 for x in range(6)]\n","print(f\"Squares: {squares}\")\n","\n","even_squares = [x**2 for x in range(10) if x % 2 == 0]\n","print(f\"Even squares: {even_squares}\")\n","\n","words = ['hello', 'world', 'deep', 'learning']\n","upper_words = [w.upper() for w in words]\n","print(f\"Upper: {upper_words}\")\n","\n","word_lengths = {w: len(w) for w in words}\n","print(f\"Word lengths: {word_lengths}\")\n","\n","matrix = [[i*3 + j for j in range(3)] for i in range(3)]\n","print(f\"Matrix: {matrix}\")\n"]))

    # KP 1.3
    cells.append(md(["---\n","\n","## 知识点 1.3：列表与元组\n","\n","列表可变（mutable），元组不可变（immutable）。\n"]))
    cells.append(md(["### 列表：增删改查（CRUD）\n"]))
    cells.append(code(["# List CRUD\n","fruits = ['apple', 'banana', 'cherry']\n","print(f\"Initial: {fruits}\")\n","print(f\"fruits[0] = {fruits[0]}\")\n","print(f\"fruits[-1] = {fruits[-1]}\")\n","\n","fruits[1] = 'blueberry'\n","print(f\"After update: {fruits}\")\n","\n","removed = fruits.pop()\n","print(f\"Popped: {removed}, remaining: {fruits}\")\n","\n","fruits.append('date')\n","fruits.insert(1, 'avocado')\n","print(f\"After append/insert: {fruits}\")\n","\n","nums = [3, 1, 4, 1, 5, 9, 2, 6]\n","print(f\"\\nSorted: {sorted(nums)}\")\n","print(f\"Count of 1: {nums.count(1)}\")\n","print(f\"Index of 5: {nums.index(5)}\")\n"]))
    cells.append(md(["### 切片\n","\n","语法：`seq[start:stop:step]`\n"]))
    cells.append(code(["# Slicing\n","nums = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]\n","print(f\"nums[2:5]   = {nums[2:5]}\")\n","print(f\"nums[:4]    = {nums[:4]}\")\n","print(f\"nums[6:]    = {nums[6:]}\")\n","print(f\"nums[::2]   = {nums[::2]}\")\n","print(f\"nums[::-1]  = {nums[::-1]}\")\n","print(f\"nums[-3:]   = {nums[-3:]}\")\n"]))
    cells.append(md(["### 元组：不可变序列\n"]))
    cells.append(code(["# Tuples\n","point = (3, 4)\n","print(f\"point = {point}\")\n","\n","x, y = point\n","print(f\"Unpacked: x={x}, y={y}\")\n","\n","first, *rest = [1, 2, 3, 4, 5]\n","print(f\"first={first}, rest={rest}\")\n","\n","not_a_tuple = (42)\n","a_tuple = (42,)\n","print(f\"type((42))  = {type(not_a_tuple).__name__}\")\n","print(f\"type((42,)) = {type(a_tuple).__name__}\")\n","\n","grid = {}\n","grid[(0, 0)] = 'start'\n","grid[(1, 2)] = 'end'\n","print(f\"Grid: {grid}\")\n"]))

    # KP 1.4
    cells.append(md(["---\n","\n","## 知识点 1.4：字典与集合\n"]))
    cells.append(md(["### 字典：键值操作\n"]))
    cells.append(code(["# Dict operations\n","config = {'learning_rate': 0.001, 'batch_size': 32, 'epochs': 100, 'optimizer': 'adam'}\n","print(f\"Learning rate: {config['learning_rate']}\")\n","print(f\"Get with default: {config.get('momentum', 0.9)}\")\n","\n","config['learning_rate'] = 0.0001\n","config['weight_decay'] = 1e-4\n","print(f\"\\nUpdated config: {config}\")\n","\n","del config['weight_decay']\n","print(f\"After delete: {config}\")\n","\n","print(\"\\nIterating over config:\")\n","for key, value in config.items():\n","    print(f\"  {key}: {value}\")\n"]))
    cells.append(code(["# Dict comprehension and merging\n","squares_dict = {x: x**2 for x in range(6)}\n","print(f\"Squares dict: {squares_dict}\")\n","\n","default_config = {'lr': 0.01, 'epochs': 50, 'batch_size': 16}\n","user_config = {'lr': 0.001, 'epochs': 100}\n","merged = default_config | user_config  # Python 3.9+\n","print(f\"Merged config: {merged}\")\n","merged2 = {**default_config, **user_config}\n","print(f\"Merged (unpacking): {merged2}\")\n"]))
    cells.append(md(["### 集合：去重与集合运算\n","\n","包含-排斥原理：$$|A \\\\cup B| = |A| + |B| - |A \\\\cap B|$$\n"]))
    cells.append(code(["# Set operations\n","A = {1, 2, 3, 4, 5}\n","B = {4, 5, 6, 7, 8}\n","print(f\"A | B (union)           = {A | B}\")\n","print(f\"A & B (intersection)    = {A & B}\")\n","print(f\"A - B (difference)      = {A - B}\")\n","print(f\"A ^ B (symmetric diff)  = {A ^ B}\")\n","\n","union_size = len(A | B)\n","formula_size = len(A) + len(B) - len(A & B)\n","print(f\"\\nInclusion-exclusion holds: {union_size == formula_size}\")\n","\n","data = [1, 2, 2, 3, 3, 3, 4, 4, 4, 4]\n","unique = list(set(data))\n","print(f\"\\nOriginal: {data}\")\n","print(f\"Unique: {unique}  (order not preserved)\")\n","unique_ordered = list(dict.fromkeys(data))\n","print(f\"Unique (ordered): {unique_ordered}\")\n"]))
    cells.append(md(["### 可变与不可变类型\n","\n","| 可变（mutable） | 不可变（immutable） |\n","|------------------|----------------------|\n","| `list` | `tuple` |\n","| `dict` | `str` |\n","| `set` | `int`, `float`, `bool` |\n"]))
    cells.append(code(["# Mutable vs immutable\n","s = 'hello'\n","try:\n","    s[0] = 'H'\n","except TypeError as e:\n","    print(f\"String is immutable: {e}\")\n","\n","a = [1, 2, 3]\n","b = a\n","b.append(4)\n","print(f\"a = {a}, b = {b}\")\n","print(f\"a is b: {a is b}\")\n","\n","c = a.copy()\n","c.append(5)\n","print(f\"a = {a}, c = {c}\")\n","print(f\"a is c: {a is c}\")\n"]))

    # Pitfalls
    cells.append(md(["---\n","\n","## 常见误区\n","\n","### 误区 1：可变默认参数（预告）\n","默认参数在函数**定义**时求值，不是调用时。\n","### 误区 2：混淆 `==` 和 `is`\n","### 误区 3：列表切片是浅拷贝\n","### 误区 4：在 for 循环中修改列表\n"]))
    cells.append(code(["# Pitfall 1: Mutable default argument (preview)\n","def append_to(item, target=[]):\n","    target.append(item)\n","    return target\n","\n","result1 = append_to(1)\n","print(f\"First call:  {result1}\")\n","result2 = append_to(2)\n","print(f\"Second call: {result2}\")  # [1, 2]!\n","print(f\"Same object: {result1 is result2}\")\n","\n","def append_to_fixed(item, target=None):\n","    if target is None:\n","        target = []\n","    target.append(item)\n","    return target\n","\n","print(f\"\\nFixed first call:  {append_to_fixed(1)}\")\n","print(f\"Fixed second call: {append_to_fixed(2)}\")\n"]))
    cells.append(code(["# Pitfall 2: == vs is\n","a = [1, 2, 3]\n","b = [1, 2, 3]\n","print(f\"a == b: {a == b}  # Same value?\")\n","print(f\"a is b: {a is b}  # Same object?\")\n","\n","x = 256\n","y = 256\n","print(f\"256 is 256: {x is y}\")  # True (cached)\n","\n","value = None\n","if value is None:\n","    print(\"value is None (using is)\")\n"]))
    cells.append(code(["# Pitfall 3: Slicing is shallow copy\n","original = [[1, 2], [3, 4], [5, 6]]\n","shallow = original[:]\n","shallow[0][0] = 99\n","print(f\"Original: {original}\")  # Affected!\n","\n","import copy\n","original2 = [[1, 2], [3, 4], [5, 6]]\n","deep = copy.deepcopy(original2)\n","deep[0][0] = 99\n","print(f\"Original2: {original2}\")  # Unchanged\n"]))
    cells.append(code(["# Pitfall 4: Modifying list during iteration\n","numbers = [1, 2, 3, 4, 5, 6]\n","bad_copy = list(numbers)\n","for n in bad_copy:\n","    if n % 2 == 0:\n","        bad_copy.remove(n)\n","print(f\"Bad removal result: {bad_copy}\")\n","\n","good_result = [n for n in numbers if n % 2 != 0]\n","print(f\"Good result: {good_result}\")\n"]))

    # Exercises
    cells.append(md(["---\n","\n","## 实操练习\n"]))
    cells.append(code(["# Exercise 1: List manipulation\n","raw_data = [3, -1, 4, -1, 5, -9, 2, -6, 5, 3]\n","filtered = [x for x in raw_data if x >= 0]\n","squared = [x**2 for x in filtered]\n","result = sorted(squared, reverse=True)\n","print(f\"Result: {result}\")\n","assert result == [25, 25, 16, 9, 9, 4]\n","print(\"Exercise 1 PASSED\")\n"]))
    cells.append(code(["# Exercise 2: Dictionary operations\n","words = ['deep', 'learning', 'deep', 'neural', 'network',\n","         'deep', 'learning', 'convolutional', 'neural', 'network',\n","         'deep', 'learning', 'recurrent']\n","freq = {}\n","for w in words:\n","    freq[w] = freq.get(w, 0) + 1\n","top3 = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:3]\n","print(f\"Top 3: {top3}\")\n","assert top3[0][0] == 'deep'\n","print(\"Exercise 2 PASSED\")\n"]))
    cells.append(code(["# Exercise 3: Set operations\n","exp_a = {101, 102, 103, 104, 105, 106}\n","exp_b = {104, 105, 106, 107, 108}\n","both = exp_a & exp_b\n","only_a = exp_a - exp_b\n","all_users = exp_a | exp_b\n","print(f\"Both: {sorted(both)}\")\n","print(f\"Only A: {sorted(only_a)}\")\n","print(f\"All: {sorted(all_users)}\")\n","assert len(all_users) == len(exp_a) + len(exp_b) - len(both)\n","print(\"Exercise 3 PASSED\")\n"]))

    cells.append(md(["---\n","\n","## 小结\n","\n","| 知识点 | 关键内容 |\n","|--------|----------|\n","| 1.1 基本语法 | 变量、数据类型、运算符、f-string |\n","| 1.2 控制流 | if-elif-else、for/while、列表推导式 |\n","| 1.3 列表与元组 | CRUD、切片、解包、不可变性 |\n","| 1.4 字典与集合 | 键值操作、集合运算、可变性 |\n","\n","下一步：继续学习 **函数、作用域与模块**（知识点 1.5–1.7）。\n"]))

    return {"cells": cells, "metadata": make_metadata(), "nbformat": 4, "nbformat_minor": 4}


def build_02():
    cells = []
    cells.append(md(["# 模块一：Python 编程核心（下）\n","\n","## 02 函数、作用域与模块\n","\n","本 notebook 覆盖知识点 1.5–1.7。\n","\n","### 学习目标\n","\n","- 定义函数并使用多种参数形式\n","- 理解变量作用域和 LEGB 规则，编写闭包\n","- 使用模块和包组织代码，理解 `__name__ == '__main__'` 模式\n","\n","> **训练技巧 T1-2**：虚拟环境隔离项目！每个项目用独立的 conda 环境，避免依赖冲突。\n"]))

    # KP 1.5
    cells.append(md(["---\n","\n","## 知识点 1.5：函数定义与参数\n","\n","函数是代码复用的基本单位。数学上，函数是输入到输出的映射：\n","\n","$$f(x) = ax^2 + bx + c$$\n"]))
    cells.append(md(["### 基本函数定义\n"]))
    cells.append(code(["# Basic function definition\n","def quadratic(x, a, b, c):\n","    \"\"\"Compute ax^2 + bx + c.\"\"\"\n","    return a * x**2 + b * x + c\n","\n","result = quadratic(2, a=1, b=-3, c=2)\n","print(f\"f(2) = {result}\")\n","\n","def greet(name):\n","    print(f\"Hello, {name}!\")\n","\n","greet('Deep Learning')\n","print(f\"greet() returns: {greet('PyTorch')}\")  # None\n"]))
    cells.append(md(["### 位置参数与关键字参数\n"]))
    cells.append(code(["# Positional and keyword arguments\n","def train_model(model_name, lr, epochs, batch_size=32, optimizer='adam'):\n","    return {'model': model_name, 'lr': lr, 'epochs': epochs,\n","            'batch_size': batch_size, 'optimizer': optimizer}\n","\n","cfg1 = train_model('resnet18', 0.001, 50)\n","print(f\"Config 1: {cfg1}\")\n","\n","cfg2 = train_model(lr=0.01, epochs=100, model_name='vgg16')\n","print(f\"Config 2: {cfg2}\")\n"]))
    cells.append(md(["### 默认参数\n"]))
    cells.append(code(["# Default arguments\n","def create_layer(in_features, out_features, activation='relu', dropout=0.0):\n","    return {'in': in_features, 'out': out_features,\n","            'activation': activation, 'dropout': dropout}\n","\n","layer1 = create_layer(128, 64)\n","print(f\"Layer 1: {layer1}\")\n","\n","layer2 = create_layer(64, 10, activation='softmax', dropout=0.5)\n","print(f\"Layer 2: {layer2}\")\n"]))
    cells.append(md(["### `*args` 和 `**kwargs`\n","\n","- `*args`：收集多余的位置参数为元组\n","- `**kwargs`：收集多余的关键字参数为字典\n"]))
    cells.append(code(["# *args and **kwargs\n","def summarize_losses(*losses, **metadata):\n","    avg_loss = sum(losses) / len(losses) if losses else 0\n","    print(f\"Losses: {losses}\")\n","    print(f\"  Average: {avg_loss:.4f}\")\n","    if metadata:\n","        print(f\"  Metadata: {metadata}\")\n","\n","summarize_losses(0.5, 0.3, 0.2, 0.15, 0.1)\n","summarize_losses(0.5, 0.3, 0.2, model='resnet', epoch=5)\n"]))
    cells.append(code(["# Unpacking with * and **\n","def train(lr, epochs, batch_size, optimizer):\n","    print(f\"Training: lr={lr}, epochs={epochs}, batch_size={batch_size}, optimizer={optimizer}\")\n","\n","config = {'lr': 0.001, 'epochs': 50, 'batch_size': 32, 'optimizer': 'adam'}\n","train(**config)\n","\n","args = [0.01, 100, 64, 'sgd']\n","train(*args)\n"]))
    cells.append(md(["### Lambda 函数\n","\n","Lambda 是匿名函数，适合简单的一行逻辑。\n"]))
    cells.append(code(["# Lambda functions\n","square = lambda x: x**2\n","print(f\"square(5) = {square(5)}\")\n","\n","models = [('resnet18', 11.7), ('vgg16', 138.4), ('mobilenet', 3.4)]\n","sorted_models = sorted(models, key=lambda m: m[1])\n","print(f\"\\nModels sorted by params (M):\")\n","for name, params in sorted_models:\n","    print(f\"  {name}: {params}M\")\n","\n","nums = [1, 2, 3, 4, 5]\n","doubled = list(map(lambda x: x * 2, nums))\n","evens = list(filter(lambda x: x % 2 == 0, nums))\n","print(f\"\\nDoubled: {doubled}\")\n","print(f\"Evens: {evens}\")\n"]))

    # KP 1.6
    cells.append(md(["---\n","\n","## 知识点 1.6：变量作用域\n","\n","### LEGB 规则\n","\n","1. **L**ocal — 函数内部\n","2. **E**nclosing — 外层嵌套函数\n","3. **G**lobal — 模块全局\n","4. **B**uilt-in — Python 内置\n"]))
    cells.append(code(["# LEGB rule\n","x = 'global'\n","\n","def outer():\n","    x = 'enclosing'\n","    def inner():\n","        x = 'local'\n","        print(f\"inner: x = '{x}'\")\n","    inner()\n","    print(f\"outer: x = '{x}'\")\n","\n","outer()\n","print(f\"global: x = '{x}'\")\n"]))
    cells.append(code(["# Without local assignment, looks up to enclosing scope\n","x = 'global'\n","def outer():\n","    x = 'enclosing'\n","    def inner():\n","        print(f\"inner: x = '{x}'\")  # Finds 'enclosing'\n","    inner()\n","outer()\n"]))
    cells.append(md(["### `global` 和 `nonlocal` 关键字\n"]))
    cells.append(code(["# global keyword\n","counter = 0\n","def increment():\n","    global counter\n","    counter += 1\n","    return counter\n","\n","print(f\"counter = {increment()}\")\n","print(f\"counter = {increment()}\")\n","print(f\"counter = {increment()}\")\n","print(f\"Global counter is now: {counter}\")\n"]))
    cells.append(code(["# nonlocal keyword\n","def make_counter(start=0):\n","    count = start\n","    def increment(step=1):\n","        nonlocal count\n","        count += step\n","        return count\n","    def get_count():\n","        return count\n","    return increment, get_count\n","\n","inc, get = make_counter(10)\n","print(f\"Count: {get()}\")\n","print(f\"Count: {inc()}\")\n","print(f\"Count: {inc(5)}\")\n","print(f\"Count: {get()}\")\n"]))
    cells.append(md(["### 闭包（Closure）\n","\n","闭包是一个函数对象，它记住了定义时的作用域中的变量。\n"]))
    cells.append(code(["# Closures\n","def make_loss_function(regularization_weight=0.0):\n","    \"\"\"Create a loss function with L2 regularization.\"\"\"\n","    def loss_fn(y_pred, y_true, weights):\n","        mse = ((y_pred - y_true) ** 2).mean()\n","        l2_reg = regularization_weight * sum(w**2 for w in weights)\n","        return mse + l2_reg\n","    return loss_fn\n","\n","import numpy as np\n","y_pred = np.array([0.9, 0.1, 0.8])\n","y_true = np.array([1.0, 0.0, 1.0])\n","weights = [0.5, -0.3, 0.8]\n","\n","loss_no_reg = make_loss_function(0.0)\n","loss_with_reg = make_loss_function(0.01)\n","print(f\"Loss without reg: {loss_no_reg(y_pred, y_true, weights):.4f}\")\n","print(f\"Loss with reg:    {loss_with_reg(y_pred, y_true, weights):.4f}\")\n","\n","print(f\"\\nClosure test: loss_no_reg is a closure = {hasattr(loss_no_reg, '__closure__')}\")\n"]))

    # KP 1.7
    cells.append(md(["---\n","\n","## 知识点 1.7：模块与包\n"]))
    cells.append(md(["### import 机制\n"]))
    cells.append(code(["# Import mechanisms\n","import math\n","print(f\"math.pi = {math.pi}\")\n","\n","from math import sqrt, pi\n","print(f\"sqrt(2) = {sqrt(2)}\")\n","\n","import numpy as np\n","print(f\"NumPy version: {np.__version__}\")\n","\n","from collections import Counter\n","counter = Counter(['a', 'b', 'a', 'c', 'a', 'b'])\n","print(f\"Counter: {counter}\")\n"]))
    cells.append(md(["### `__name__ == '__main__'` 模式\n"]))
    cells.append(code(["# Demonstrate __name__\n","print(f\"Current module __name__: '{__name__}'\")\n","print(f\"Is main: {__name__ == '__main__'}\")\n"]))
    cells.append(md(["### pip install 简介\n","\n","| 命令 | 说明 |\n","|------|------|\n","| `pip install package` | 安装最新版 |\n","| `pip install package==1.2.3` | 安装指定版本 |\n","| `pip install -r requirements.txt` | 从文件批量安装 |\n","\n","> **注意**：本课程所有必要的包已在 `dl-learning` 环境中预装。\n"]))
    cells.append(code(["# Module attributes\n","import os\n","import sys\n","print(f\"os.name: {os.name}\")\n","print(f\"sys.platform: {sys.platform}\")\n","print(f\"os module location: {os.__file__}\")\n","os_names = [n for n in dir(os) if not n.startswith('_')]\n","print(f\"Some names in os: {os_names[:10]}\")\n"]))

    # Pitfalls
    cells.append(md(["---\n","\n","## 常见误区\n","\n","### 误区 1：可变对象作为默认参数\n","### 误区 2：混淆局部变量和全局变量\n","### 误区 3：忘记 return\n","### 误区 4：覆盖内置函数名\n"]))
    cells.append(code(["# Pitfall 1: Mutable default argument\n","def add_item(item, container=[]):\n","    \"\"\"BAD!\"\"\"\n","    container.append(item)\n","    return container\n","\n","r1 = add_item('a')\n","r2 = add_item('b')\n","print(f\"First call:  {r1}\")   # ['a', 'b']!\n","print(f\"Same object: {r1 is r2}\")\n","\n","def add_item_fixed(item, container=None):\n","    if container is None:\n","        container = []\n","    container.append(item)\n","    return container\n","\n","print(f\"\\nFixed first:  {add_item_fixed('a')}\")\n","print(f\"Fixed second: {add_item_fixed('b')}\")\n"]))
    cells.append(code(["# Pitfall 2: Local vs global\n","total = 0\n","def add_to_total_correct(value):\n","    global total\n","    total += value\n","    return total\n","\n","add_to_total_correct(5)\n","add_to_total_correct(10)\n","print(f\"total = {total}\")  # 15\n","\n","# Better: avoid global\n","total2 = 0\n","def add_and_return(current_total, value):\n","    return current_total + value\n","\n","total2 = add_and_return(total2, 5)\n","total2 = add_and_return(total2, 10)\n","print(f\"total2 = {total2}\")  # 15\n"]))
    cells.append(code(["# Pitfall 3: Forgetting to return\n","def compute_accuracy(correct, total):\n","    accuracy = correct / total\n","    # Forgot 'return accuracy'\n","\n","result = compute_accuracy(90, 100)\n","print(f\"Result: {result}\")  # None!\n","\n","def compute_accuracy_fixed(correct, total):\n","    accuracy = correct / total\n","    return accuracy\n","\n","result = compute_accuracy_fixed(90, 100)\n","print(f\"Fixed result: {result}\")  # 0.9\n"]))
    cells.append(code(["# Pitfall 4: Overwriting built-in names\n","original_list = list\n","list = [1, 2, 3]  # Overwrites built-in!\n","try:\n","    x = list(range(5))  # TypeError!\n","except TypeError as e:\n","    print(f\"Error: {e}\")\n","\n","list = original_list  # Restore\n","x = list(range(5))\n","print(f\"Restored: {x}\")\n"]))

    # Exercises
    cells.append(md(["---\n","\n","## 实操练习\n","\n","### 综合练习：函数式数据处理\n"]))
    cells.append(code(["# Exercise: Functional data processing\n","from functools import reduce\n","\n","data = [-3, 5, -1, 8, 2, -7, 4, 6, -2, 9, 1, -4, 3]\n","\n","def filter_positive(numbers):\n","    return list(filter(lambda x: x > 0, numbers))\n","\n","def normalize(numbers):\n","    min_val = min(numbers)\n","    max_val = max(numbers)\n","    if max_val == min_val:\n","        return [0.0] * len(numbers)\n","    return list(map(lambda x: (x - min_val) / (max_val - min_val), numbers))\n","\n","def weighted_average(numbers, weights=None):\n","    if weights is None:\n","        return sum(numbers) / len(numbers) if numbers else 0\n","    total_weight = sum(weights)\n","    return sum(n * w for n, w in zip(numbers, weights)) / total_weight\n","\n","positive = filter_positive(data)\n","print(f\"Positive: {positive}\")\n","\n","normalized = normalize(positive)\n","print(f\"Normalized: {[round(x, 3) for x in normalized]}\")\n","\n","avg = weighted_average(positive)\n","print(f\"Simple average: {avg:.2f}\")\n","\n","weights = [0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0]\n","wavg = weighted_average(positive, weights)\n","print(f\"Weighted average: {wavg:.2f}\")\n","\n","assert len(positive) == 8\n","assert all(0 <= x <= 1 for x in normalized)\n","assert abs(avg - sum(positive) / len(positive)) < 1e-10\n","print(\"\\nExercise PASSED\")\n"]))

    cells.append(md(["---\n","\n","## 小结\n","\n","| 知识点 | 关键内容 |\n","|--------|----------|\n","| 1.5 函数定义与参数 | 位置/关键字/默认参数、*args/**kwargs、lambda |\n","| 1.6 变量作用域 | LEGB 规则、global/nonlocal、闭包 |\n","| 1.7 模块与包 | import 机制、__name__=='__main__'、pip 简介 |\n","\n","下一步：继续学习 **面向对象编程**（知识点 1.8–1.10）。\n"]))

    return {"cells": cells, "metadata": make_metadata(), "nbformat": 4, "nbformat_minor": 4}


def main():
    notebooks_dir = Path(__file__).parent.parent / "notebooks"
    notebooks_dir.mkdir(exist_ok=True)

    nb1 = build_01()
    path1 = notebooks_dir / "01_python_basics.ipynb"
    with open(path1, "w", encoding="utf-8") as f:
        json.dump(nb1, f, ensure_ascii=False, indent=1)
    print(f"Wrote {path1}")

    nb2 = build_02()
    path2 = notebooks_dir / "02_functions_scope.ipynb"
    with open(path2, "w", encoding="utf-8") as f:
        json.dump(nb2, f, ensure_ascii=False, indent=1)
    print(f"Wrote {path2}")

if __name__ == "__main__":
    main()

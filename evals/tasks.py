"""evals/tasks.py — jeu fixe de tâches. `check` = tests cachés (jamais montrés à l'agent), `ref` = solution de référence."""

from __future__ import annotations

PYTEST_INI = "[pytest]\n"   # marqueur pour que l'agent détecte pytest comme sur un vrai projet

TASKS: dict[str, dict] = {
    "add": {
        "request": "Crée calc.py avec une fonction add(a: int, b: int) -> int et ses tests pytest.",
        "seed": {},
        "ref": {"calc.py": "def add(a: int, b: int) -> int:\n    return a + b\n"},
        "check": "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n    assert add(-1, 1) == 0\n",
    },
    "slugify": {
        "request": (
            "Crée slug.py avec slugify(text: str) -> str: minuscules, mots séparés par un seul '-', "
            "caractères non alphanumériques supprimés, sans '-' en début ou fin. Ajoute des tests pytest."
        ),
        "seed": {},
        "ref": {
            "slug.py": (
                "import re\n\n\ndef slugify(text: str) -> str:\n"
                "    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')\n"
            ),
        },
        "check": (
            "from slug import slugify\n\n\ndef test_slugify():\n"
            "    assert slugify('Hello World') == 'hello-world'\n"
            "    assert slugify('  Hello,   World!  ') == 'hello-world'\n"
            "    assert slugify('a--b') == 'a-b'\n    assert slugify('') == ''\n"
        ),
    },
    "fix-bug": {
        "request": "moving_avg dans stats.py renvoie de mauvaises valeurs (erreur de bornes). Corrige-la et ajoute un test.",
        "seed": {
            "stats.py": (
                "def moving_avg(values: list[float], k: int) -> list[float]:\n"
                "    return [sum(values[i:i + k]) / k for i in range(len(values) - k)]\n"
            ),
        },
        "ref": {
            "stats.py": (
                "def moving_avg(values: list[float], k: int) -> list[float]:\n"
                "    return [sum(values[i:i + k]) / k for i in range(len(values) - k + 1)]\n"
            ),
        },
        "check": (
            "from stats import moving_avg\n\n\ndef test_moving_avg():\n"
            "    assert moving_avg([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]\n"
            "    assert moving_avg([1, 2, 3], 3) == [2.0]\n"
        ),
    },
    "add-feature": {
        "request": (
            "Ajoute à la classe Stack (stack.py) une méthode peek() qui renvoie le dernier élément sans le retirer "
            "et lève IndexError si la pile est vide. Ne casse pas push/pop. Ajoute des tests."
        ),
        "seed": {
            "stack.py": (
                "class Stack:\n    def __init__(self) -> None:\n        self._items: list[int] = []\n\n"
                "    def push(self, x: int) -> None:\n        self._items.append(x)\n\n"
                "    def pop(self) -> int:\n        return self._items.pop()\n"
            ),
        },
        "ref": {
            "stack.py": (
                "class Stack:\n    def __init__(self) -> None:\n        self._items: list[int] = []\n\n"
                "    def push(self, x: int) -> None:\n        self._items.append(x)\n\n"
                "    def pop(self) -> int:\n        return self._items.pop()\n\n"
                "    def peek(self) -> int:\n        if not self._items:\n            raise IndexError('empty')\n"
                "        return self._items[-1]\n"
            ),
        },
        "check": (
            "import pytest\nfrom stack import Stack\n\n\ndef test_stack():\n"
            "    s = Stack()\n    s.push(1)\n    s.push(2)\n    assert s.peek() == 2\n    assert s.pop() == 2\n"
            "    assert s.pop() == 1\n    with pytest.raises(IndexError):\n        s.peek()\n"
        ),
    },
    "validate-input": {
        "request": (
            "Crée age.py avec parse_age(s: str) -> int: convertit une chaîne en entier, lève ValueError si ce n'est "
            "pas un entier ou si la valeur n'est pas entre 0 et 150. Ajoute des tests."
        ),
        "seed": {},
        "ref": {
            "age.py": (
                "def parse_age(s: str) -> int:\n    age = int(s)\n    if not 0 <= age <= 150:\n"
                "        raise ValueError('hors bornes')\n    return age\n"
            ),
        },
        "check": (
            "import pytest\nfrom age import parse_age\n\n\ndef test_parse_age():\n"
            "    assert parse_age('42') == 42\n    assert parse_age('0') == 0\n    assert parse_age('150') == 150\n"
            "    for bad in ('abc', '', '-1', '151', '1.5'):\n        with pytest.raises(ValueError):\n"
            "            parse_age(bad)\n"
        ),
    },
}

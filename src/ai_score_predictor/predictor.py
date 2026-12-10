"""A small Beta-Binomial predictor based on the ProbityX competition entry.

Source: https://github.com/omuili/probityx-aims-2026
Copyright (c) 2026 Olanrewaju Muili. Licensed under MIT.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

M = 2.0

def predict(input: list[dict], labeled: list | None = None) -> float:
    """Estimate success using matching model and benchmark observations."""
    subject, item = input
    benchmark = item.get("benchmark_id")
    successes = total = 0
    for (observed_subject, observed_item), label in (labeled or []):
        if observed_subject != subject or observed_item.get("benchmark_id") != benchmark:
            continue
        successes += int(label)
        total += 1
    return float((M / 2 + successes) / (M + total))

if __name__ == "__main__":
    subject = {"name": "example-model"}
    item = {"benchmark_id": "biology"}
    history = [([subject, item], result) for result in [1, 1, 0, 1]]
    print(f"Predicted probability: {predict([subject, item], history):.1%}")

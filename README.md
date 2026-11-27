# llm-retry-lint

Static Python AST linter for LLM client error-handling anti-patterns, derived from our empirical study of 300 open-source Python LLM applications.

## Rules

| Rule | Severity | Description |
|---|---|---|
| `LLM001` | warning | LLM SDK client (`OpenAI`, `AsyncOpenAI`, `Anthropic`, `AsyncAnthropic`, etc.) instantiated without an explicit `timeout=` parameter |
| `LLM002` | error | Retry loop around an LLM call catches bare `except:` or `except Exception:` (retrying permanent 4xx errors) |
| `LLM003` | error | Application-level retry loop or retry decorator wraps an LLM SDK client without `max_retries=0` (nested retries) |
| `LLM004` | warning | Exception handler around an LLM call silently returns `None`, `""`, `{}`, `[]`, or a literal constant without propagating failure |
| `LLM005` | warning | Retry loop around an LLM call has no `sleep` / backoff delay between attempts |

## Usage

```bash
python3 llm_retry_lint.py path/to/project
python3 llm_retry_lint.py --json path/to/project
```

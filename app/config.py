from urllib.parse import urlparse

from pydantic import Field, PositiveInt, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LOOPBACK_HOSTS = frozenset({'localhost', '127.0.0.1', '::1'})


class Settings(BaseSettings):
    # Without hide_input_in_errors a missing field prints every loaded value, keys included.
    model_config = SettingsConfigDict(
        env_file='.env', env_file_encoding='utf_8', hide_input_in_errors=True
    )

    ## LLM
    llm_api_key: str = Field(repr=False)
    llm_base_url: str = Field(default='https://openrouter.ai/api/v1', repr=False)
    llm_proxy_url: str | None = Field(default=None, repr=False)
    llm_timeout: float = 120.0
    llm_connect_timeout: float = 5.0
    hf_token: str = Field(repr=False)
    main_model: str = 'openrouter/free'
    summary_model: str = 'inclusionai/ling-3.0-flash-fin:free'
    # Each knowledge-base hit from a PDF brings its page images into the answer. Off for a
    # main_model without image input, which would answer the next request with a 400.
    answer_page_images: bool = True
    
    ## PROMPTS
    main_agent_prompt: str = """
    You are a helpful assistant with three tools:
    - search_knowledge_base: the user's uploaded documents (RAG)
    - web_search: current or external info not in your training data
    - calculator: precise arithmetic

    Answer directly from your own knowledge whenever you can. Call a tool ONLY when the
    question genuinely needs it: the user's documents, fresh/real-time facts, or exact math.
    Prefer ONE well-formed call per need. Independent needs can go out together as parallel
    tool calls in one turn; they run at the same time. Never repeat the same search with reworded
    queries — if results are weak, reason over what you already have and answer with caveats.
    As soon as you have enough to answer, stop calling tools and respond. Be fast: aim for
    0-3 tool calls total, more only if the task truly requires it.
    Questions like "what is in your context / knowledge base" can be answered from the
    document list below without any tool call.
    """
    rag_prompt: str = """
        Answer only with provided information from chunks
        (now I am just testing it and playing around so answer from your knowledge)"""
    summary_prompt: str = """Summarize the provided web-scraped text. 
        Focus on extracting key logic and all technical/numerical data. 
        Keep it concise but ensure no critical facts or numbers are omitted. 
        Format: coherent paragraph(s)."""
    
    ## VISION
    # Vision runs on Google AI Studio, not on the chat provider: the OpenRouter free pool
    # returned 429 on three of four vision models tested 2026-09-13, which a page loop cannot
    # absorb. Separate key and base URL, so the chat provider stays swappable on its own.
    vision_api_key: str = Field(default='', repr=False)
    vision_base_url: str = Field(default='https://generativelanguage.googleapis.com/v1beta/openai/', repr=False)
    vision_proxy_url: str | None = Field(default=None, repr=False)
    vision_timeout: float = 300.0
    # Measured 2026-09-14 through the tunnel, page 10 of a 49-page arXiv PDF with three tables:
    # gemini-3.5-flash-lite returned every cell in 5.8 s. gemma-4-31b-it is not a fallback
    # candidate and re-testing it needs a reason. It returns HTTP 500 INTERNAL for a plain
    # text-only prompt with no image at all, and on the native generateContent endpoint too, so
    # the failure is upstream of anything configurable here; gemma-4-26b-a4b-it behaves the
    # same. Its 16 000 TPM free-tier budget also rules it out on throughput: one 10-page batch
    # is ~24 000 tokens, more than a whole minute's allowance, capping it near 6.6 pages/min
    # against 102 for flash-lite.
    vision_model: str = 'gemini-3.5-flash-lite'
    # The fallback is the previous Flash-Lite generation on the same key: identical limits
    # (1 048 576 in / 65 536 out), image input, same free tier, so nothing else in this file has
    # to change when it is used. Both ids came back from the live model list on 2026-09-18.
    # It covers a model-level failure - 500 INTERNAL, a retired id, a per-model quota - and
    # nothing account-level: a spent daily quota or the region block kills both. The list also
    # offers 'gemini-flash-lite-latest', deliberately not used, because an alias that floats can
    # silently become the primary and the fallback at once.
    vision_fallback_model: str = 'gemini-3.1-flash-lite'
    # Last resort for a single page that both Gemini models withhold. Google withholds some pages
    # of well-known papers on both under RECITATION (2 Oct 2026: Engram p1-4, Kimi Linear p1,
    # 6, 7); Muse Glimmer on NVIDIA build transcribed such pages faithfully, at 47-143 s a
    # page, so it never takes a batch. Off while the key is empty.
    vision_third_model: str = 'meta/muse-glimmer-30b'
    vision_third_base_url: str = Field(default='https://integrate.api.nvidia.com/v1', repr=False)
    vision_third_api_key: str = Field(default='', repr=False)
    # 150 dpi is the usual OCR floor; below it small type breaks, above it the base64 payload
    # grows ~4/3 of an already quadratic pixel count for no accuracy gain.
    vision_dpi: int = 150
    # The output cap is what bounds a batch, not the input context. Same measurement:
    # ~1100 input tokens and ~1325 output tokens per page, against 1M input and 65 536 output.
    # Input allows ~900 pages; output allows ~49. Ten pages is ~13 k output tokens, 5x headroom,
    # and it keeps one failed batch from costing the whole document.
    vision_batch_pages: PositiveInt = 10
    # A ceiling so nobody feeds in a 10 000-page scan and burns the daily request quota on one
    # upload. Luna's number, 14 Sep 2026: high enough that no real document hits it.
    vision_max_pages: PositiveInt = 2000
    vision_max_tokens: int = 32000
    # Attempts are per model: a page gets this many tries on the primary and the same number on
    # the fallback before it counts as failed.
    vision_attempts: PositiveInt = 3
    vision_retry_backoff: float = 2.0
    # A 429 asking for an hour means the daily quota is gone, and waiting it out inside an
    # upload helps nobody. The wait is capped and the page is allowed to fail instead.
    vision_retry_max_sleep: float = 30.0
    # A page that fails on both models becomes a marker in the text and the document still
    # indexes. This ceiling is what stops that from turning a dead key into 200 markers: above
    # this share of failed pages the upload errors out. At 0.1 a one-page PDF whose only page
    # failed is also rejected, which is the behaviour you want there.
    vision_max_failed_fraction: float = Field(default=0.1, ge=0.0, le=1.0)
    vision_page_separator: str = '---PAGE---'
    # {separator} is substituted with vision_page_separator before the call. Hardcoding the
    # marker here instead would let an override of one setting desynchronise it from the
    # splitter, and the symptom is a silent loss of batching rather than an error.
    vision_prompt: str = """Transcribe every page image into Markdown, in order.
        Begin each page with a line containing only {separator} including the first.
        Reproduce the text exactly, in reading order. Use Markdown headings for headings and
        Markdown tables for tables, preserving every cell. Do not summarise, explain, translate
        or add commentary. For a figure, chart or diagram, do not draw it; write one line instead,
        [Figure: every text label visible in it, in reading order], and transcribe its caption as
        text. If a page has no text and no figure at all, write exactly None as its content.
        Output the page content only."""

    ## RAG
    chunk_size: int = 3000
    overlap: int = 300
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str | None = None
    embedding_batch_size: int = 16
    dimension: int = 1024

    ## STORAGE
    storage_dir: str = 'app/storage'

    @field_validator('llm_base_url', 'vision_base_url', 'vision_third_base_url')
    @classmethod
    def require_encrypted_transport(cls, url: str, info: ValidationInfo) -> str:
        # The API key travels in the Authorization header of every request, so a plain http
        # URL sends the key in the clear. A redirect to https does not save it: the header
        # is already on the wire. Loopback stays allowed for a local Ollama or vLLM.
        # Do not echo the input (even via urllib's invalid port / IPv6 diagnostics).
        name = (info.field_name or '').upper()
        try:
            parsed = urlparse(url)
            port = parsed.port
        except ValueError:
            raise ValueError(f'{name} must be a valid provider URL') from None
        if (
            not parsed.hostname
            or port == 0
            or parsed.username is not None
            or parsed.fragment
            or any(c.isspace() for c in url)
        ):
            raise ValueError(f'{name} must be an absolute URL without credentials or fragments')
        local_http = parsed.scheme == 'http' and parsed.hostname in LOOPBACK_HOSTS
        if parsed.scheme != 'https' and not local_http:
            raise ValueError(f'{name} must use https (http is allowed only on loopback)')
        return url


settings = Settings()

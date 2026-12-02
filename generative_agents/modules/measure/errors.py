class LLMCallError(RuntimeError):
    """模型调用重试耗尽。不返回任何替代值,由上层记录并把本次运行标为无效。"""

    def __init__(self, caller, model, attempts, last_error):
        self.caller = caller
        self.model = model
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(
            "LLM call '{}' ({}) failed after {} attempts: {}".format(
                caller, model, attempts, last_error
            )
        )


# 401/403 也算服务故障:密钥过期或被换掉时,换好密钥能接着跑
SERVICE_STATUS = {401, 402, 403, 408, 429}
# 这些报错等几分钟也不会恢复(要等额度周期或充值),直接停,不浪费重试
STOP_NOW_CODES = ("model_monthly_limit", "insufficient_credits", "subscription_required")


class ServiceHTTPError(RuntimeError):
    """OpenAI 兼容接口返回非 200。"""

    def __init__(self, status, body):
        self.status = status
        self.body = body
        super().__init__("HTTP {}: {}".format(status, body[:200]))


class ServiceUnavailable(RuntimeError):
    """模型或向量服务暂时用不了(额度到顶、限流、断网、5xx、密钥失效),与模型输出无关。

    运行不判无效:暂停,之后从最近一个完整的步续跑。
    """

    def __init__(self, service, reason):
        self.service = service
        self.reason = reason
        super().__init__("{} service unavailable: {}".format(service, reason))


def _status_of(exc):
    if isinstance(exc, ServiceHTTPError):
        return exc.status
    return getattr(exc, "status_code", None)  # openai SDK 的 APIStatusError


def is_service_error(exc):
    import requests

    if isinstance(exc, requests.RequestException):
        return True
    status = _status_of(exc)
    if status is not None:
        return status in SERVICE_STATUS or status >= 500
    try:
        import openai
    except ImportError:
        return False
    return isinstance(exc, openai.APIConnectionError)


def needs_stop_now(exc):
    return is_service_error(exc) and any(code in str(exc) for code in STOP_NOW_CODES)

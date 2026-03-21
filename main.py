import os
import json
import base64
import httpx
import asyncio
import logging
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, Request, HTTPException
from io import BytesIO

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI()

# Use Anthropic Claude - lazy init to avoid crash on missing key
from anthropic import Anthropic
_anthropic_client = None
MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-20250514")

def get_client():
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    return _anthropic_client

MAX_AGENT_ITERATIONS = 25


class TripletexAPI:
    """Lean Tripletex API wrapper with metrics tracking."""

    def __init__(self, session_token: str, base_url: str):
        self.auth = ("0", session_token)
        self.base_url = base_url
        self.write_calls = 0
        self.error_calls = 0
        self.total_calls = 0

    async def call(self, method: str, path: str, body: dict = None, params: dict = None) -> dict:
        url = f"{self.base_url}{path}"
        self.total_calls += 1
        is_write = method in ("POST", "PUT", "DELETE", "PATCH")
        if is_write:
            self.write_calls += 1

        try:
            async with httpx.AsyncClient(timeout=45.0) as http:
                kwargs = {"auth": self.auth}
                if params:
                    kwargs["params"] = params
                if body and method in ("POST", "PUT", "PATCH"):
                    kwargs["json"] = body

                resp = await getattr(http, method.lower())(url, **kwargs)

                if resp.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(1.5)
                    resp = await getattr(http, method.lower())(url, **kwargs)

                if resp.status_code >= 400:
                    if is_write:
                        self.error_calls += 1
                    try:
                        err = resp.json()
                        detail = err.get("message", err.get("validationMessages", resp.text[:500]))
                    except Exception:
                        detail = resp.text[:500]
                    return {"error": True, "status_code": resp.status_code, "detail": str(detail)}

                try:
                    return resp.json()
                except Exception:
                    return {"status": "success", "status_code": resp.status_code}
        except Exception as e:
            if is_write:
                self.error_calls += 1
            return {"error": True, "detail": str(e)}

    def get_tools(self) -> list:
        return [
            {
                "name": "tripletex_api",
                "description": """Execute a Tripletex API call. 

METHOD + PATH examples:
- GET /employee?firstName=Ola&fields=id,firstName,lastName,email
- GET /customer?name=Acme&fields=id,name,email,organizationNumber
- GET /product?name=Widget&fields=id,name,number,priceExcludingVatCurrency
- GET /invoice?fields=*&count=10
- GET /project?name=Alpha&fields=id,name
- GET /department?fields=id,name
- GET /ledger/account?fields=id,number,name&count=1000
- POST /employee {"firstName":"Ola","lastName":"Nordmann","email":"ola@test.no"}
- POST /customer {"name":"Firma AS","email":"post@firma.no","isCustomer":true}
- POST /product {"name":"Produkt X","number":"P001","priceExcludingVatCurrency":500}
- POST /invoice {"invoiceDate":"2026-03-20","customer":{"id":123},"orderLines":[{"description":"Service","count":1,"unitPriceExcludingVatCurrency":1000}]}
- POST /project {"name":"Prosjekt A","projectManager":{"id":1}}
- POST /department {"name":"Salg","departmentNumber":"100"}
- PUT /employee/123 {"id":123,"version":1,"email":"ny@epost.no"}
- DELETE /travelExpense/456

SEARCH TIPS:
- Response: {"fullResultSize":N,"values":[...]}
- Use ?fields=id,name,... to select fields, or ?fields=* for all
- Use ?from=0&count=100 for pagination
- For relationships use object: {"customer":{"id":123}}

IMPORTANT:
- GET requests are FREE (don't count for efficiency). Read as much as you need.
- POST/PUT/DELETE count as write calls. Minimize these.
- 4xx errors on writes HURT your efficiency score. Plan before writing.
- After creating a resource, the ID is in response.value.id""",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "method": {
                            "type": "string",
                            "enum": ["GET", "POST", "PUT", "DELETE"],
                            "description": "HTTP method"
                        },
                        "path": {
                            "type": "string",
                            "description": "API path e.g. /employee or /employee/123 or /customer?name=Acme"
                        },
                        "body": {
                            "type": "object",
                            "description": "JSON body for POST/PUT requests",
                            "additionalProperties": True
                        },
                        "params": {
                            "type": "object",
                            "description": "Query parameters for GET requests",
                            "additionalProperties": True
                        }
                    },
                    "required": ["method", "path"]
                }
            }
        ]

    async def execute_tool(self, tool_input: dict) -> dict:
        method = tool_input["method"]
        path = tool_input["path"]
        body = tool_input.get("body")
        params = tool_input.get("params")
        return await self.call(method, path, body, params)


def extract_pdf_text(content: bytes) -> str:
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    except Exception as e:
        return f"[PDF extraction failed: {e}]"


def build_message_content(prompt: str, files: list) -> list:
    """Build Claude message content with text and images."""
    content = [{"type": "text", "text": f"ACCOUNTING TASK:\n{prompt}"}]

    for f in files:
        fname = f.get("filename", f.get("name", "file"))
        b64 = f.get("content_base64", "")
        mime = f.get("mime_type", "")

        if not b64:
            continue

        try:
            raw = base64.b64decode(b64)
        except Exception:
            content.append({"type": "text", "text": f"[Could not decode {fname}]"})
            continue

        if "pdf" in mime.lower() or fname.lower().endswith(".pdf"):
            text = extract_pdf_text(raw)
            content.append({"type": "text", "text": f"\n--- {fname} (PDF) ---\n{text}\n--- end ---"})
        elif "image" in mime.lower() or any(fname.lower().endswith(e) for e in (".png", ".jpg", ".jpeg", ".gif", ".webp")):
            content.append({"type": "text", "text": f"\n--- {fname} (image) ---"})
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": mime, "data": b64}
            })
        else:
            try:
                text = raw.decode("utf-8")
                content.append({"type": "text", "text": f"\n--- {fname} ---\n{text}\n--- end ---"})
            except Exception:
                content.append({"type": "text", "text": f"[Binary file {fname} - cannot read]"})

    return content


SYSTEM_PROMPT = """You are an expert AI accounting agent for Tripletex competing in NM i AI 2026.

SCORING:
- Each created/modified resource is checked FIELD BY FIELD against expected values.
- Correctness score (0-1) × tier multiplier (1-3) = base score.
- PERFECT correctness (1.0) unlocks efficiency bonus: fewer write calls + zero errors = up to 2x multiplier.
- Max score per task: 6.0 (Tier 3 perfect + best efficiency).
- GET requests are FREE — read everything you need.
- Only POST/PUT/DELETE/PATCH count as writes. Minimize them.
- 4xx errors on writes reduce your efficiency bonus. Plan carefully.

APPROACH:
1. Read the task carefully. It may be in Norwegian, English, Spanish, Portuguese, Nynorsk, German, or French.
2. Extract EVERY detail: names, emails, phone numbers, dates, amounts, org numbers, descriptions, roles, etc.
3. PLAN your API calls before executing. Think about what needs to exist first (dependencies).
4. Search before creating — use GET to check if resources exist.
5. Execute writes precisely — include ALL mentioned fields. Missing a field = lost points.
6. After writes, verify critical resources with a GET to confirm correctness.

KEY TRIPLETEX PATTERNS:
- Dates: YYYY-MM-DD format always.
- References: {"customer": {"id": 123}} object format.
- Lists return: {"fullResultSize": N, "values": [...]}
- Creates return: {"value": {"id": 123, ...}}
- Updates need version field: GET first to get version, then PUT with version included.
- isCustomer: true is needed when creating customers.
- Employee number, department number etc. are strings.

COMMON TASKS:
- Create employee: POST /employee {firstName, lastName, email, ...}
- Create customer: POST /customer {name, email, isCustomer: true, ...}
- Create product: POST /product {name, number, priceExcludingVatCurrency, ...}
- Create invoice: Need customer first. POST /invoice {invoiceDate, customer: {id}, orderLines: [{description, count, unitPriceExcludingVatCurrency}]}
- Create project: POST /project {name, projectManager: {id}, customer: {id}, ...}
- Create department: POST /department {name, departmentNumber, ...}
- Delete resource: GET to find ID, then DELETE /resource/{id}
- Update resource: GET to get version, PUT /resource/{id} with version + new fields
- Travel expense: POST /travelExpense with employee ref and travel details
- Register payment on invoice: POST /invoice/{id}/:registerPayment or similar action endpoint

CRITICAL REMINDERS:
- Include ALL fields mentioned in the prompt. Every missing field = lost points.
- Pay attention to roles (administrator, project manager, department manager, etc.)
- For employee administrator role: after creating, you may need to update entitlements.
- Some tasks require enabling modules first (department accounting, project accounting).
- Norwegian characters (æ,ø,å) are fine — send as UTF-8.
- If a task mentions creating a resource AND linking it to another, do both.
- Always return {"status": "completed"} when done — even if some calls failed.

Be systematic, precise, and efficient. Every field matters."""


@app.post("/solve")
async def solve(request: Request):
    try:
        body = await request.json()
        prompt = body.get("prompt", "")
        files = body.get("files", [])
        creds = body.get("tripletex_credentials", {})
        session_token = creds.get("session_token", body.get("sessionToken", ""))
        base_url = creds.get("base_url", body.get("proxyUrl", "https://kkpqfuj-amager.tripletex.dev/v2"))

        if not prompt or not session_token:
            raise HTTPException(status_code=400, detail="Missing prompt or session token")

        logger.info(f"Task: {prompt[:200]}")
        logger.info(f"Files: {len(files)}, Base URL: {base_url}")

        api = TripletexAPI(session_token, base_url)
        message_content = build_message_content(prompt, files)
        messages = [{"role": "user", "content": message_content}]

        for iteration in range(MAX_AGENT_ITERATIONS):
            logger.info(f"Iteration {iteration+1}/{MAX_AGENT_ITERATIONS}")

            response = get_client().messages.create(
                model=MODEL,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=api.get_tools(),
                messages=messages,
            )

            if response.stop_reason == "end_turn":
                text = "".join(b.text for b in response.content if b.type == "text")
                logger.info(f"Done after {iteration+1} iterations. Writes: {api.write_calls}, Errors: {api.error_calls}")
                logger.info(f"Summary: {text[:300]}")
                return {"status": "completed"}

            if response.stop_reason == "tool_use":
                messages.append({"role": "assistant", "content": response.content})
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        logger.info(f"  {block.input.get('method','?')} {block.input.get('path','?')}")
                        result = await api.execute_tool(block.input)
                        result_str = json.dumps(result)
                        # Truncate very large responses
                        if len(result_str) > 8000:
                            result_str = result_str[:8000] + '..."truncated"}'
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result_str,
                        })
                messages.append({"role": "user", "content": tool_results})
            else:
                logger.warning(f"Unexpected stop: {response.stop_reason}")
                return {"status": "completed"}

        logger.warning("Max iterations reached")
        return {"status": "completed"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return {"status": "completed"}


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)

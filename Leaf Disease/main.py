import os
import json
import logging
import re
import sys
from typing import Dict, Optional, List, Any
from dataclasses import dataclass, field
from datetime import datetime

from groq import Groq
from dotenv import load_dotenv


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

ALLOWED_DISEASE_TYPES = frozenset(
    {
        "fungal",
        "bacterial",
        "viral",
        "pest",
        "nutrient deficiency",
        "healthy",
        "invalid_image",
        "unknown",
    }
)
ALLOWED_SEVERITY = frozenset({"mild", "moderate", "severe", "none", "unknown"})


@dataclass
class DiseaseAnalysisResult:
    disease_detected: bool
    disease_name: Optional[str]
    disease_type: str
    severity: str
    confidence: float
    symptoms: List[str]
    possible_causes: List[str]
    treatment: List[str]
    analysis_timestamp: str = field(default_factory=lambda: datetime.now().astimezone().isoformat())


class LeafDiseaseDetector:
    """
    Vision-LLM-based leaf screening via Groq. Outputs are suggestive, not guaranteed accurate.
    For highest reliability, pair with a model trained on labeled plant-disease datasets.
    """

    DEFAULT_MODEL_NAME = "meta-llama/llama-4-scout-17b-16e-instruct"
    DEFAULT_TEMPERATURE = 0.15
    DEFAULT_MAX_TOKENS = 1200

    _JSON_REPAIR_PROMPT = (
        "Your previous reply was not valid JSON. Reply with ONE JSON object only, "
        "no markdown fences, no commentary. Use this exact schema:\n"
        '{"disease_detected": bool, "disease_name": string or null, '
        '"disease_type": string, "severity": string, "confidence": number, '
        '"symptoms": [string], "possible_causes": [string], "treatment": [string]}'
    )

    def __init__(self, api_key: Optional[str] = None):
        load_dotenv()
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        self.client = Groq(api_key=self.api_key)
        self.model_name = os.environ.get("MODEL_NAME", self.DEFAULT_MODEL_NAME)
        logger.info("Leaf Disease Detector initialized (model=%s)", self.model_name)

    def create_analysis_prompt(self) -> str:
        return """You are assisting with plant leaf health screening from a single image.

RULES (follow strictly):
1) If the image is NOT clearly a plant leaf or plant foliage (e.g. person, animal, object, indoor scene, text-only), return disease_type exactly "invalid_image" using the template below.
2) If it IS plant material, pick the most likely diagnosis based on visible signs. If details are limited, return a broad category and a non-specific name (e.g. "Leaf spot (unspecified)") rather than refusing to decide.
3) Confidence must be 0–100 and reflect image clarity and how diagnostic the signs are.
4) Symptoms, causes, and treatment must be short practical bullet-style strings. Treatment is general good practice (sanitation, isolation, extension office)—not a prescription for restricted chemicals.
5) Output MUST be a single JSON object only. No markdown code fences, no text before or after the JSON.

invalid_image template:
{"disease_detected": false, "disease_name": null, "disease_type": "invalid_image", "severity": "none", "confidence": 95, "symptoms": ["Image does not show a clear plant leaf"], "possible_causes": ["Non-plant or unusable image"], "treatment": ["Upload a well-lit close-up photo of a single leaf or plant part"]}

valid leaf template (choose disease_type from: fungal, bacterial, viral, pest, nutrient deficiency, healthy):
{"disease_detected": true or false, "disease_name": "specific name or null", "disease_type": "one of the allowed values", "severity": "mild" or "moderate" or "severe" or "none", "confidence": 0-100, "symptoms": ["..."], "possible_causes": ["..."], "treatment": ["..."]}"""

    def analyze_leaf_image_base64(
        self,
        base64_image: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not isinstance(base64_image, str) or not base64_image:
            raise ValueError("base64_image must be a non-empty string")

        if base64_image.startswith("data:"):
            base64_image = base64_image.split(",", 1)[1]

        temperature = self.DEFAULT_TEMPERATURE if temperature is None else temperature
        max_tokens = self.DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens

        content = self._call_model(base64_image, temperature, max_tokens, self.create_analysis_prompt())
        try:
            parsed = self._parse_response(content)
        except ValueError:
            logger.warning("Primary parse failed; retrying with JSON repair prompt")
            content2 = self._call_model(base64_image, 0.0, max_tokens, self._JSON_REPAIR_PROMPT)
            parsed = self._parse_response(content2)

        return {**parsed.__dict__}

    def _call_model(
        self,
        base64_image: str,
        temperature: float,
        max_tokens: int,
        text_prompt: str,
    ) -> str:
        logger.info("Calling Groq vision model")
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                        },
                    ],
                }
            ],
            temperature=temperature,
            max_completion_tokens=max_tokens,
            top_p=1,
            stream=False,
            stop=None,
        )
        raw = completion.choices[0].message.content
        if not raw:
            raise ValueError("Empty response from model")
        return raw

    def _extract_json_object(self, text: str) -> str:
        s = text.strip()
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
            s = re.sub(r"\s*```\s*$", "", s)
        start, end = s.find("{"), s.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("No JSON object found in model response")
        return s[start : end + 1]

    def _parse_response(self, response_content: str) -> DiseaseAnalysisResult:
        cleaned = self._extract_json_object(response_content)
        disease_data = json.loads(cleaned)
        logger.info("Response parsed as JSON")
        return self._normalize_result(disease_data)

    def _normalize_result(self, d: Dict[str, Any]) -> DiseaseAnalysisResult:
        disease_detected = bool(d.get("disease_detected", False))
        disease_name = d.get("disease_name")
        if disease_name is not None and not isinstance(disease_name, str):
            disease_name = str(disease_name) if disease_name is not None else None

        dtype = str(d.get("disease_type", "unknown")).strip().lower()
        if dtype not in ALLOWED_DISEASE_TYPES:
            dtype = "unknown"

        sev = str(d.get("severity", "unknown")).strip().lower()
        if sev not in ALLOWED_SEVERITY:
            sev = "unknown"

        try:
            conf = float(d.get("confidence", 0))
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(100.0, conf))

        def _str_list(x: Any) -> List[str]:
            if x is None:
                return []
            if isinstance(x, str):
                return [x.strip()] if x.strip() else []
            if isinstance(x, list):
                out = []
                for i in x:
                    if isinstance(i, str) and i.strip():
                        out.append(i.strip())
                    elif i is not None:
                        out.append(str(i).strip())
                return out[:20]
            return []

        return DiseaseAnalysisResult(
            disease_detected=disease_detected,
            disease_name=disease_name,
            disease_type=dtype,
            severity=sev,
            confidence=conf,
            symptoms=_str_list(d.get("symptoms")),
            possible_causes=_str_list(d.get("possible_causes")),
            treatment=_str_list(d.get("treatment")),
        )


def main():
    try:
        LeafDiseaseDetector()
        print("Leaf Disease Detector initialized")
        print("Use analyze_leaf_image_base64() with base64 image data.")
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()

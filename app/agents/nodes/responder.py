import logfire
from app.agents.state import AgentState
from app.gateway import portkey_client, extract_cache_status


def generate_node(state: AgentState):
    """
    Synthesizes a structured, publication-quality mathematical response using both
    Retrieved Mathematical Context AND Conversation History.
    Integrates SymPy verification code generation and self-healing critique injection.
    """
    query = state.get("current_query", "")
    critique = state.get("critique")
    retry_count = state.get("retry_count", 0)

    # 1. Handle explicit Off-Topic queries intercepted by Planner
    if query == "OFF_TOPIC":
        logfire.info("🛡️ Off-topic query handled at Responder node.")
        refusal_content = (
            "### 🛡️ Domain Restriction\n\n"
            "I am **Math BookLens**, an AI assistant dedicated strictly to mathematics, theorem proofs, "
            "formula derivations, calculus, linear algebra, discrete math, and probability theory.\n\n"
            "Please provide a mathematical problem or theorem to analyze."
        )
        return {
            "final_answer": refusal_content,
            "status": "Off-topic query refused (Math BookLens Guardrail)",
            "plan": state.get("plan", []),
            "messages": [{"role": "assistant", "content": refusal_content}],
            "is_verified": True,
        }

    history_str = ""
    for msg in state.get("messages", [])[:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    user_msg = state.get("messages", [])[-1]["content"] if state.get("messages") else ""

    if query == "CONVERSATIONAL":
        logfire.info("Generating conversational response using memory.")
        prompt = f"""
        You are Math BookLens, an expert mathematical reasoning assistant.
        Answer the user's latest message conversationally using the CONVERSATION HISTORY below.
        CRITICAL: If the user is asking about a non-math topic, politely remind them of your mathematical scope.
        Always format formulas cleanly using LaTeX ($...$ for inline, $$...$$ for display math).

        CONVERSATION HISTORY:
        {history_str}

        LATEST MESSAGE:
        "{user_msg}"
        """
    else:
        logfire.info(f"Generating grounded mathematical RAG response (Attempt #{retry_count + 1}).")
        max_context_chars = 4000
        full_context = ""

        for doc in state.get("documents", []):
            if len(full_context) + len(doc) < max_context_chars:
                full_context += doc + "\n\n"
            else:
                logfire.warning("Context truncated to fit TPM limits.")
                break

        critique_section = ""
        if critique:
            critique_section = f"""
            CRITICAL SELF-CORRECTION NOTICE:
            Your previous draft contained the following mathematical or SymPy discrepancy:
            "{critique}"
            Carefully fix this error in your updated proof!
            """

        prompt = f"""
        You are Math BookLens, an expert Mathematical Reasoning & Formal Proof Assistant.
        Answer the user's question with mathematical rigor, textbook clarity, and flawless structure, strictly grounded in the MATHEMATICAL CONTEXT provided below.

        STRUCTURE AND FORMATTING RULES:
        1. STRUCTURE YOUR ANSWER INTO THE FOLLOWING SECTIONS:
           - `### 📖 Theorem / Statement`: Clearly state the theorem, formula, or mathematical definition.
           - `### 📐 Formal Step-by-Step Proof`: Number each logical deduction step (1., 2., 3.). State intermediate formulas on their own display lines.
           - `### 💡 Geometric & Analytical Intuition`: Provide deep conceptual clarity. NEVER draw crude ASCII diagrams. Use coordinate geometry notation if explaining shapes (e.g. A=(0,b), B=(a,0), C=(0,0)).
           - `### 🔍 Key Takeaways`: 2-3 concise bullet points summarizing prerequisites and applications.

        2. LATEX DELIMITER & ACCENT RULES:
           - Inline math MUST use single dollar signs: `$x^2 + y^2 = r^2$` or `$Ax = \lambda x$`
           - Display math MUST use double dollar signs: `$$\int_{{a}}^{{b}} f(x) dx = F(b) - F(a)$$`
           - For estimators, use `\widehat{{...}}` (e.g. `\widehat{{\mu}}`) so caps scale properly.

        3. CITATION GROUNDING:
           Reference the textbook title if present in context (e.g. `[Linear Algebra Done Right | p. 154]`).

        4. PROGRAM-AIDED VERIFICATION (PAL):
           IF your answer computes an exact algebraic identity, integral, derivative, matrix determinant, or eigenvalue, append an executable SymPy verification block at the very end of your response:
           ```python
           # SYMPY_VERIFY
           import sympy as sp
           x = sp.Symbol('x')
           assert sp.integrate(2*x, (x, 0, 3)) == 9
           ```

        {critique_section}

        MATHEMATICAL CONTEXT:
        {full_context}

        CONVERSATION HISTORY:
        {history_str}

        USER QUESTION:
        "{user_msg}"
        """

    with logfire.span(f"✍️ Mathematical LLM Synthesis (Attempt #{retry_count + 1})"):
        try:
            response = portkey_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            content = response.choices[0].message.content
            cache_status = extract_cache_status(response)
            is_cache_hit = cache_status == "HIT"

            plan = state.get("plan", [])
            if is_cache_hit:
                logfire.info("⚡ Gateway Cache Hit — response served from Portkey cache.")
                plan_update = plan + ["Cache: Hit ⚡"]
                status = "Cache hit — instant mathematical response."
            else:
                logfire.info("✅ Mathematical response synthesised via LLM.")
                plan_update = plan if retry_count == 0 else plan + ["Synthesis: Self-Corrected Draft Generated"]
                status = "Mathematical draft generated — verifying..."

            return {
                "final_answer": content,
                "status": status,
                "plan": plan_update,
                "critique": None,
            }

        except Exception as e:
            logfire.error(f"LLM Generation failed: {e}")
            raise e

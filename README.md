# AI Equipment Booking Assistant

A Streamlit app that lets users book equipment in natural language. It uses
Groq for tool calling, MongoDB Atlas for storage, and plain Python for all
validation and booking rules.

## Features

- Check equipment availability for a date and time
- Create, modify and cancel reservations with confirmation
- Prevent overlapping bookings and support quantity > 1
- Find bookings by ID, user, date or equipment
- Browse equipment and add new items
- Dashboard with live metrics and upcoming bookings
- Backend test suite with 37 pytest tests
- Evaluation script with real, calculated metrics

## Project structure

```text
equipment-booking-assistant/
├── app.py                    # Streamlit UI
├── chatbot/
│   ├── llm.py                # Groq client and tool-calling loop
│   ├── prompts.py            # System prompt
│   └── tools.py              # Tool schemas and execution
├── config/settings.py        # Environment variables
├── database/
│   ├── mongodb.py            # Connection and indexes
│   └── seed_data.py          # Sample equipment
├── services/
│   ├── equipment_service.py
│   └── booking_service.py    # Booking rules and conflict checks
├── evaluation/
│   ├── evaluator.py          # Evaluation runner
│   ├── test_cases.py         # Test case data
│   └── test_booking.py       # pytest suite
├── utils/datetime_utils.py
├── requirements.txt
└── .env.example
```

## Setup

1. Create and activate a virtual environment:

```bash
cd equipment-booking-assistant
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

2. Install the dependencies:

```bash
pip install -r requirements.txt
```

3. Create your `.env` file:

```bash
cp .env.example .env
```

Fill in:

```env
GROQ_API_KEY=your_groq_key
GROQ_MODEL=openai/gpt-oss-120b
MONGODB_URI=mongodb+srv://USER:PASSWORD@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority
DATABASE_NAME=equipment_booking_db
APP_TIMEZONE=UTC
```

For MongoDB Atlas, create a free cluster, add a database user, and allow your
IP address under **Network Access**. The model must support tool calling.

4. Load the sample equipment:

```bash
python -m database.seed_data
```

5. Start the app:

```bash
streamlit run app.py
```

Open <http://localhost:8501>.

## Evaluation

Run the deterministic backend tests:

```bash
pytest -v
```

Run the backend evaluation (conflict + database, no Groq calls):

```bash
python -m evaluation.evaluator
```

Add the Groq intent/entity test (10 messages, at most 10 API calls):

```bash
python -m evaluation.evaluator --llm
```

Skip the database part:

```bash
python -m evaluation.evaluator --no-database
```

All percentages are calculated from executed results. If `GROQ_API_KEY` or
`MONGODB_URI` is missing, that section is reported as **not run**.

## Evaluation summary 
Run at: 2026-12-13T09:08:28.969625+00:00
 - Conflict detection accuracy: 100.0% (8/8)
 - Database success rate: 100.0% (9/9)
 - Intent accuracy: 100.0% (17/17 LLM cases, 10 API calls)
 - Entity extraction accuracy: 100.0%
 - Overall (executed cases): 34/34 passed (100.0%)

## Flow diagram

```mermaid
flowchart TD
    U([User message]) --> UI[Streamlit chat UI]
    UI --> LLM[Groq LLM<br/>chooses a tool and extracts arguments]

    LLM -->|read tool| EXEC[Python tool executor]
    LLM -->|create / modify / cancel| VAL[Validate request<br/>no write yet]
    VAL --> PEND[Show pending action]
    PEND -->|No| UI
    PEND -->|Yes| EXEC

    EXEC --> SVC[Booking and equipment services<br/>validation + conflict rule]
    SVC <--> DB[(MongoDB Atlas)]
    SVC --> RESULT[Tool result]
    RESULT --> LLM
    LLM --> REPLY[Final answer]
    REPLY --> UI
```

Read tools (`check_availability`, `get_equipment`, `get_reservations`) run
immediately. Write tools (`create_booking`, `modify_booking`,
`cancel_booking`) are validated first and only executed after the user
confirms. The LLM never writes to MongoDB directly.

## How it works

- The LLM chooses a tool and extracts arguments. It never touches MongoDB.
- Python validates every request before any database operation.
- Create, modify and cancel actions are stored as a pending action and only
  executed after the user confirms.
- A slot is free when
  `new_start < existing_end AND new_end > existing_start` finds fewer active
  bookings than the equipment's total quantity.
- Each reservation reserves one unit. Booking two units means two
  reservations.

## MongoDB collections

- `equipment`: `equipment_id`, `equipment_name`, `category`, `description`,
  `total_quantity`, `available`, `status`, `created_at`
- `reservations`: `booking_id`, `user_name`, `equipment_id`, `equipment_name`,
  `booking_date`, `start_time`, `end_time`, `status`, `created_at`,
  `updated_at`

## Limitations

- No login system; the sidebar name identifies the booking owner.
- Conflict checking and insert are separate operations, so simultaneous
  requests could race. Production use would need transactions or an atomic
  slot counter.
- One application timezone (`APP_TIMEZONE`) is used for all bookings.
- Bookings stay `active` until cancelled; there is no automatic completion.
- Groq free-tier rate limits may affect larger evaluation runs.

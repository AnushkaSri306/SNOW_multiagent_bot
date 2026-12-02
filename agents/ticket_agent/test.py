import asyncio
from .ticket_main import build_ticket_agent


async def main():

    agent = build_ticket_agent()

    negative_tests = [

        # 3. Invalid ticket number
        "Check the status of INC123.",

        # 4. Invalid comment
        "Add a comment to INC0010005: !!!",

        # 5. Update with no fields
        "Update INC0010005.",
    ]

    print("\n========== REMAINING NEGATIVE TESTS ==========\n")

    for i, query in enumerate(negative_tests, 3):

        print(f"\n--- Negative Test {i} ---")
        print("User:", query)

        try:
            result = await agent.ainvoke({
                "messages": [
                    {
                        "role": "user",
                        "content": query
                    }
                ]
            })

            print("Agent:", result["messages"][-1].content)

        except Exception as e:
            print("Expected validation failure:")
            print(type(e).__name__)
            print(e)


if __name__ == "__main__":
    asyncio.run(main())
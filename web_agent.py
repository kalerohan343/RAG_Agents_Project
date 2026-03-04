import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM
from crewai_tools import SerperDevTool, ScrapeWebsiteTool

load_dotenv()

crew_llm = LLM(
    model="gemini-3.1-pro",
    api_key=os.getenv("GEMINI"),
    max_tokens=500,
    temperature=0.7
)

def setup_web_scraping_agent():
    """Setup the web scraping agent and related components"""
    search_tool = SerperDevTool()
    scrape_tool = ScrapeWebsiteTool()

    web_search_agent = Agent(
        role="Expert Web Search Agent",
        goal="Identify and retrieve relevant web data for user queries",
        backstory="An expert in identifying valuable web sources for the user's needs",
        allow_delegation=False,
        verbose=True,
        llm=crew_llm
    )

    web_scraper_agent = Agent(
        role="Expert Web Scraper Agent",
        goal="Extract and analyze content from specific web pages identified by the search agent",
        backstory="A highly skilled web scraper, capable of analyzing and summarizing website content accurately",
        allow_delegation=False,
        verbose=True,
        llm=crew_llm
    )

    search_task = Task(
        description="Find the most relevant web page for '{topic}' and provide a link plus a short summary.",
        expected_output="A summary of the most relevant page for '{topic}', including the link and key points.",
        tools=[search_tool],
        agent=web_search_agent,
    )

    scraping_task = Task(
        description="Scrape and summarize the key insights from the identified page about '{topic}'.",
        expected_output="A concise summary of the scraped content highlighting the most important insights.",
        tools=[scrape_tool],
        agent=web_scraper_agent,
    )

    crew = Crew(
        agents=[web_search_agent, web_scraper_agent],
        tasks=[search_task, scraping_task],
        verbose=1,
        memory=False,
    )
    return crew

def get_web_content(query: str) -> str:
    """Run the CrewAI workflow to get web content for a query"""
    crew = setup_web_scraping_agent()
    result = crew.kickoff(inputs={"topic": query})

    # Prefer the summarized output
    if hasattr(result, "output") and result.output:
        return result.output
    elif hasattr(result, "raw") and result.raw:
        return str(result.raw)
    else:
        return "No web content found."


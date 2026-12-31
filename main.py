from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

load_dotenv()


def main():
    print("Hello from langchain-course!")
    information = """Mohandas Karamchand Gandhi[c] (2 October 1869 – 30 January 1948) was an Indian lawyer,[2] anti-colonial nationalist,[3] and political ethicist[4] who employed nonviolent resistance to lead the successful campaign for India's independence from British rule,[5] and whose legacy would later inspire movements for civil rights and freedom across the world. The honorific Mahātmā (Sanskrit: "great-souled", "venerable"), first applied to him in 1914 in South Africa, is now used throughout the world.[6][7]
    Born and raised in a Hindu family in coastal Gujarat, Gandhi was trained in the law at the Inner Temple in London and was called to the bar at the age of 22. After two uncertain years in India, where he was unable to start a successful law practice, Gandhi moved to South Africa in 1893 to represent an Indian merchant in a lawsuit. He went on to live in South Africa for the next 21 years. Here, Gandhi raised a family and first employed nonviolent resistance in a campaign for civil rights. In 1915, aged 45, he returned to India and soon set about organising peasants, farmers, and urban labourers to protest against discrimination and excessive land tax.
    """
    sys_pro = """You are a helpful assistant that summarizes about person {information} provided to you.
    1) Summarize the information in 3 sentences.
    2) Provide a list of 3 key points about the person.
    """
    system_prompt = PromptTemplate(
        input_variables=["information"],
        template=sys_pro)
    
    #llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    llm = ChatOllama(model="gemma3:270m", temperature=0)
    chain = system_prompt | llm
    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":
    main()

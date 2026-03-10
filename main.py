from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

# .env ファイルに書かれた環境変数を読み込む。
# ここでは主に OPENAI_API_KEY を読み込むために使う。
load_dotenv()


def main():
    print("Hello from langchain-course!")

    # モデルに渡す元データ。
    # 今回は Elon Musk に関する長い文章をそのまま文字列として用意している。
    #
    # ポイント:
    # - この文章自体が「要約の材料」になる
    # - モデルは外部検索しているわけではなく、この文章だけをもとに応答する
    information = """
    Elon Reeve Musk FRS (/ˈiːlɒn/ EE-lon; born June 28, 1971) is a businessman, known for his leadership of Tesla, SpaceX, X (formerly Twitter), and the Department of Government Efficiency (DOGE). Musk has been the wealthiest person in the world since 2021; as of May 2025, Forbes estimates his net worth to be US$424.7 billion.

Born to a wealthy family in Pretoria, South Africa, Musk emigrated in 1989 to Canada. He received bachelor's degrees from the University of Pennsylvania in 1997 before moving to California, United States, to pursue business ventures. In 1995, Musk co-founded the software company Zip2. Following its sale in 1999, he co-founded X.com, an online payment company that later merged to form PayPal, which was acquired by eBay in 2002. That year, Musk also became an American citizen.

In 2002, Musk founded the space technology company SpaceX, becoming its CEO and chief engineer; the company has since led innovations in reusable rockets and commercial spaceflight. Musk joined the automaker Tesla as an early investor in 2004 and became its CEO and product architect in 2008; it has since become a leader in electric vehicles. In 2015, he co-founded OpenAI to advance artificial intelligence (AI) research but later left; growing discontent with the organization's direction and their leadership in the AI boom in the 2020s led him to establish xAI. In 2022, he acquired the social network Twitter, implementing significant changes and rebranding it as X in 2023. His other businesses include the neurotechnology company Neuralink, which he co-founded in 2016, and the tunneling company the Boring Company, which he founded in 2017.

Musk was the largest donor in the 2024 U.S. presidential election, and is a supporter of global far-right figures, causes, and political parties. In early 2025, he served as senior advisor to United States president Donald Trump and as the de facto head of DOGE. After a public feud with Trump, Musk left the Trump administration and announced he was creating his own political party, the America Party.

Musk's political activities, views, and statements have made him a polarizing figure, especially following the COVID-19 pandemic. He has been criticized for making unscientific and misleading statements, including COVID-19 misinformation and promoting conspiracy theories, and affirming antisemitic, racist, and transphobic comments. His acquisition of Twitter was controversial due to a subsequent increase in hate speech and the spread of misinformation on the service. His role in the second Trump administration attracted public backlash, particularly in response to DOGE.
    """

    # プロンプトの「ひな型」。
    #
    # {information} はプレースホルダであり、
    # 実行時に実際の文字列がここへ埋め込まれる。
    #
    # f-string でも似たことはできるが、
    # PromptTemplate を使うと「未完成のテンプレート」を部品として持てる。
    # そのため LangChain の chain に組み込みやすい。
    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    # PromptTemplate オブジェクトを作成する。
    #
    # input_variables=["information"] の意味:
    # - このテンプレートは information という名前の入力を必要とする
    # - template 文字列の中に {information} があるので、それを明示している
    #
    # つまりここでは
    # 「このテンプレートには information を渡してください」
    # と定義している。
    #
    # なお、学習が進むと PromptTemplate.from_template(...) を使うことも多い。
    # その場合は input_variables を自分で書かなくてもよい。
    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    # 使用するチャットモデルを用意する。
    #
    # temperature=0:
    # - 出力のランダム性を低くする
    # - 要約や情報整理のようなタスクでは安定しやすい
    #
    # model="gpt-5.4":
    # - OpenAI のチャットモデルを指定している
    #
    # ChatOpenAI は「チャットモデルを LangChain から使うためのラッパー」。
    # ここでいう Chat model は、会話メッセージを入力として扱うモデルのこと。
    #
    # 下の ChatOllama はローカルモデルを使いたい場合の例。
    # # llm = ChatOllama(temperature=0, model="gemma3:270m")
    llm = ChatOpenAI(temperature=0, model="gpt-5.4")

    # LangChain では | で部品同士をつなげられる。
    #
    # この行は以下の流れを表している:
    # 1. PromptTemplate が入力データを使って完成したプロンプト文字列を作る
    # 2. その結果を llm に渡す
    #
    # つまり chain は
    # 「テンプレート -> モデル」
    # という処理の流れそのもの。
    chain = summary_prompt_template | llm

    # chain を実行する。
    #
    # 左側の "information":
    # - PromptTemplate 側で定義した入力変数名
    #
    # 右側の information:
    # - Python の変数
    #
    # つまり
    # 「PromptTemplate が必要としている information に、
    #   Python変数 information の値を渡す」
    # という意味になる。
    #
    # この行の内部ではざっくり次のことが行われる:
    # 1. {information} に実際の長文を埋め込む
    # 2. 完成したプロンプトを作る
    # 3. それを ChatOpenAI に渡す
    # 4. 応答を受け取る
    response = chain.invoke(input={"information": information})

    # ChatOpenAI の応答は AIMessage オブジェクトとして返る。
    # 実際の文章部分は .content に入っているので、それを表示する。
    print(response.content)


# このファイルが直接実行されたときだけ main() を動かす。
# 他のファイルから import されたときには main() は自動実行されない。
if __name__ == "__main__":
    main()

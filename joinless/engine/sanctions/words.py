# SPDX-License-Identifier: MIT
"""Word lists for reading names. General knowledge about names, taken from no sanctions list."""

ARTICLES = frozenset({"al", "el", "ul"})

PARTICLES = """
ur ud ad as ash ibn bin ben bint binti ould oglu ogli kyzy van von der den de del della di da
dos du la le of the and und et
"""

TITLES = """
mr mrs ms miss dr prof professor sir haji hajji hadji mullah mulla maulavi mawlawi maulana
sheikh shaykh shaikh sheik sayyid qari ustad colonel general major captain lieutenant brigadier
admiral engineer eng
"""

# Legal forms in the languages the lists use.
LEGAL_FORMS = """
limited ltd ltda llc llp lp ooo oao zao pao ao nao plc inc incorporated corp corporation co
company cie gmbh mbh ag kg kgaa ug sarl sa sas srl spa nv bv sl slu ab as oy oyj aps kft zrt
nyrt bt rt doo dd ad ood eood sp tov too tdo chao pat prat pjsc ojsc cjsc jsc pjs psc pjsco jsco
pty pvt private bhd sdn fze fzco fzc fz dmcc wll est cv sab spzoo liability joint stock public
open closed partnership enterprise establishment obshchestvo otkrytoe zakrytoe publichnoe
nepublichnoe obschestvo s ogranichennoi aktsionernoe otvetstvennostiu sociedad societe sociedade
societa anonima anonyme responsabilite responsabilidad limitee limitada gesellschaft
aktiengesellschaft beschrankter haftung sherkat sherkate shirkat sahami khas masuliyat
"""
STOCK_FORMS = "ao oao zao pao jsc ojsc cjsc pjsc stock sa ag plc"
LIMITED_FORMS = "ooo llc ltd limited gmbh sarl srl tov"

# The same, as folded stems of declined Russian words.
LEGAL_FORM_STEMS = (
    "obSestv",
    "ograniCen",
    "otvetstven",
    "akcionern",
    "publiCn",
    "nepubliCn",
    "otkrit",
    "zakrit",
)

# What the words of Russian company names mean, by folded stem. The lists carry the same
# company translated in one place and only transliterated in another.
MEANINGS = """
nauCnoisledovatel=research
nauCn=scientific
isledovatel=research
naukoemk=scientific
proizvodstven=production
predpriati=enterprise
obedineni=association
institut=institute
konstruktorsk=design
biuro=bureau
central=central
centr=center
gosudarstven=state
masinostroen=engineering
masinostroitel=engineering
meCanik=mechanical
mekhaniCesk=mechanical
priborostro=instrument
pribor=instrument
instrument=instrument
elektron=electronic
electron=electronic
elektriCesk=electric
kimiCesk=chemical
kimi=chemistry
fiziCesk=physics
fizik=physics
kompani=company
grup=group
gk=group
imeni=named
im=named
nazvan=named
sudostroitel=shipbuilding
sudoremont=shiprepair
aviacion=aviation
federaln=federal
unitarn=unitary
opitn=experimental
pilot=experimental
torgov=trading
dom=house
fond=fund
foundation=fund
mezdunarodn=international
moskovsk=moscow
moskva=moscow
rosisk=russian
rusk=russian
voen=military
morsk=marine
sistem=system
system=system
teknologi=technology
technolog=technology
teCnolog=technology
informacion=information
energetiCesk=energy
energetik=energy
neft=oil
gaz=gas
kosmiCesk=space
raketn=rocket
avtomatik=automation
kombinat=plant
zavod=plant
factori=plant
vork=plant
plant=plant
specialn=special
osob=special
tekniCesk=technical
teCnical=technical
promislen=industrial
industri=industrial
razvit=development
laboratori=laboratory
radio=radio
fabrik=plant
nii=research institute
npo=scientific production association
npp=scientific production enterprise
npk=scientific production company
okb=experimental design bureau
kb=design bureau
skb=special design bureau
ckb=central design bureau
fgup=federal state unitary enterprise
gup=state unitary enterprise
td=trading house
"""

# Spellings of one name that folding alone does not bring together, one group a line.
VARIANTS = """
zhang chang cheung teo
li lee ri yi rhee
chen chan tan
wang wong
huang hwang wong
xu hsu tsui
xie hsieh tse
zhou chou chow
wu ng
lin lam lim
liu lau liew
zhao chao chiu
cai tsai choi
he ho
guo kuo kwok
yang yeung
zheng cheng
xiao hsiao siu
zhu chu
sun suen
ma mah
gao kao ko
kim gim
pak park bak
choe choi
jong jung chung jeong chong
kang gang
im lim rim
ro roh no
chol cheol chul
hyok hyuk hyeok
yong young yeong ryong
song sung seong
un eun
su soo
alexander aleksandr alexandre oleksandr aliaksandr aleksander alejandro iskander
sergey sergei serhii serhiy siarhei serguei
nikolay nikolai mykola mikalai nicholas nicolas
dmitry dmitri dmitriy dzmitry dmytro
vladimir volodymyr uladzimir wladimir
andrey andrei andriy andrii andrew andre
mikhail mykhailo mykhaylo mikhael michael michel
yuri iouri yuriy iurii yury
evgeny yevgeny evgenii eugene yevhen evgueni
aleksey alexei oleksii oleksiy aliaksei alexey
igor ihor ihar
oleg oleh aleh
pavel pavlo paul pablo
petr pyotr piotr petro peter pierre
viktor victor viktar
konstantin kostiantyn constantin
vasily vasyl vasil basil
ivan john jean ioann yahya
grigory hryhorii ryhor gregory
gennady hennadii henadz
elena olena alena helen helena
natalia nataliya natallia
tatiana tetiana tatsiana
ekaterina kateryna katsiaryna catherine
yusuf youssef joseph yousef iosif yusif
ibrahim ebrahim abraham ibragim avraham
muhammad mohammed mohamed mohammad mahomed magomed mehmet muhammed mohamad mohd md
ahmad ahmed akhmed ahmet akhmad
hussein husain hossein huseyin husayn hussain
hassan hasan hasen khasan
ali aly
omar umar omer
osama usama
abdullah abdallah abdulla
qadhafi gaddafi kadhafi gadhafi kadafi
yaqub yakub jacob iakov yakov
musa moussa moses
ismail esmail ismael
suleiman soleiman sulaiman suleyman solomon
david daoud dawood dawud
said saeed sayed saied sayid
mahmud mahmoud
khalid khaled halid
jamal gamal djamal
"""

# Names so widespread that sharing one says little.
COMMON_NAMES = """
smith johnson williams brown jones miller davis wilson anderson taylor thomas moore martin
jackson white harris clark lewis robinson walker young allen king wright scott green baker adams
nelson hall campbell mitchell roberts carter phillips evans turner james john robert michael
william david richard joseph charles mary patricia jennifer linda elizabeth susan anna maria
sarah daniel paul mark george peter christopher garcia rodriguez martinez hernandez lopez
gonzalez perez sanchez ramirez torres flores gomez diaz cruz morales reyes ortiz gutierrez
chavez ramos ruiz alvarez mendoza vasquez castillo jimenez moreno romero jose juan carlos luis
jorge miguel pedro antonio francisco manuel jesus silva santos oliveira souza pereira ferreira
costa joao muller schmidt schneider fischer weber meyer wagner hans klaus rossi russo ferrari
bianchi mario giuseppe dubois durand bernard petit jean pierre marie nowak kowalski ivanov
petrov smirnov kuznetsov popov sokolov vasiliev mikhailov novikov fedorov morozov volkov
alekseev lebedev semenov egorov pavlov kozlov stepanov nikolaev orlov andreev makarov nikitin
zakharov aleksandr sergey vladimir dmitry andrey aleksey mikhail nikolay yuri ivan igor oleg
pavel viktor evgeny roman denis anton maksim olga elena natalia irina tatiana svetlana ekaterina
ivanova petrova wang li zhang liu chen yang huang zhao wu zhou xu sun ma zhu hu guo he lin gao
luo wei fang jun min jie lei tao ming hong bin bo hui hua yan ping kim lee park choi jung yong
chol nguyen tran le pham hoang phan vu dang bui sato suzuki takahashi tanaka watanabe muhammad
ahmad ali hassan hussein ibrahim khan abdullah omar yusuf mahmoud khalid said salem saleh
mustafa hamid karim rashid nasser jamal abbas mousa ismail suleiman salman hamza bilal tariq
faisal fatima aisha hasan reza mohammadi hosseini ahmadi karimi mehdi hamad malik iqbal hussain
ahmed singh kumar sharma patel gupta das devi ram begum akhtar yilmaz kaya demir celik mehmet
mohamed diallo traore musa abubakar okafor
"""

# Words of company names that say what a company does or where, not which one it is.
TRADE_WORDS = """
agency airlines airways aviation bank banking business center centre chemical commercial
commerce company construction consulting corporation development electronics energy engineering
enterprise enterprises establishment exchange export factory finance financial first foundation
fund general global group holding holdings import industrial industries industry institute
insurance international investment investments logistics machinery management marine maritime
materials metal metals mining national new oil petroleum plant production products project
public research science scientific service services shipping society state steel supply
technical technologies technology trade trading transport union university world
"""

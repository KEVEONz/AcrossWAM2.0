import json,re,html
from pathlib import Path
P=Path(__file__).resolve().parent
R=P/'vla_raw'
def load_arxiv(i): return json.loads((R/(i+'.json')).read_text())
def load_doi(d):
 for f in R.glob('*.json'):
  if f.stem.lower()==d.replace('/','_').lower(): return json.loads(f.read_text())
 raise FileNotFoundError(d)
def field(bib,key):
 m=re.search(r'\b'+key+r'\s*=\s*\{',bib,re.I)
 if not m:return None
 start=m.end();level=1
 for i in range(start,len(bib)):
  if bib[i]=='{':level+=1
  elif bib[i]=='}':
   level-=1
   if not level:return bib[start:i]
 raise ValueError(key)
def clean(s):return ' '.join(s.split())
def display(s):
 if ', ' in s:
  last,first=s.split(', ',1);return first+' '+last
 return s
items=[]
def add(key,i,clause,boundary,source=None,venue=None,doi=None,kind='misc',fields=None,notes=None):
 a=load_arxiv(i);title=a['citation_title'][0];authors=a['citation_author'];year=int(a['citation_date'][0][:4]);bfields={}
 sources=[a['url']]
 if source:
  sources.append(source)
 if fields:bfields.update(fields)
 if doi:
  m=load_doi(doi)
  sources.append('https://api.crossref.org/works/'+doi)
  title=m['title'][0];authors=[z['family']+', '+z.get('given','') for z in m['author']]
  year=m.get('published-print',m['published'])['date-parts'][0][0]
  if 'container-title' in m:
   bfields['journal' if kind=='article' else 'booktitle']=m['container-title'][0]
  for src,dst in [('volume','volume'),('issue','number'),('page','pages')]:
   if src in m:bfields[dst]=m[src].replace('-','--') if src=='page' else m[src]
  bfields['doi']=doi
 if source and source.endswith('.html') and 'mlr.press' in source:
  prefix={'2303.03378':'palme_pmlr','2210.03094':'vima_pmlr','2504.16054':'pi05_pmlr'}[i]
  b=(R/(prefix+'.bib')).read_text();title=field(b,'title');authors=re.split(r'\s+and\s+',clean(field(b,'author')));year=int(field(b,'year'))
  for k in ['booktitle','pages','volume','series','publisher']:
   x=field(b,k)
   if x:bfields[k]=x
 if i in ['2212.06817','2501.09747','2502.19645']:
  prefix={'2212.06817':'rt1_rss','2501.09747':'fast_rss','2502.19645':'oft_rss'}[i]
  b=(R/(prefix+'.bib')).read_text();title=field(b,'title').strip('{}');authors=re.split(r'\s+AND\s+',clean(field(b,'author')))
  year=int(field(b,'year'));bfields['booktitle']=field(b,'booktitle');bfields['doi']=field(b,'doi')
 if i=='2504.16054':
  # PMLR lowercases this author; corroborated normal name casing on arXiv.
  authors=[x.replace('ichter, brian','Ichter, Brian') for x in authors]
 if i in ['2410.07864','2311.01378']:
  prefix={'2410.07864':'rdt1b_iclr_bib','2311.01378':'roboflamingo_iclr_bib'}[i]
  b=(R/(prefix+'.txt')).read_text();title=field(b,'title');authors=re.split(r'\s+and\s+',clean(field(b,'author')));year=int(field(b,'year'))
  for k in ['booktitle','pages']:
   bfields[k]=field(b,k)
  sources.append('https://proceedings.iclr.cc/paper_files/paper/'+('2001-' if i=='2410.07864' else '3820-')+'/bibtex')
 if i=='2310.08864':
  # Publisher title includes a footnote and collaboration attribution, not a subtitle.
  title='Open X-Embodiment: Robotic Learning Datasets and RT-X Models'
  bfields['booktitle']='2024 IEEE International Conference on Robotics and Automation (ICRA)'
 if kind=='misc':
  bfields.update(eprint=i,archivePrefix='arXiv',primaryClass='cs.LG' if i=='2506.01844' else 'cs.RO')
 bfields['url']=source or a['url']
 bfields={'title':title,'author':' and '.join(authors),'year':str(year),**bfields}
 item={'bibkey':key,'title':title.replace('{','').replace('}',''),'authors':[clean(display(s)) for s in authors], 'authors_bibtex':authors,'year':year,'venue_status':venue or 'arXiv preprint','doi':bfields.get('doi'),'arxiv':i,'primary_urls_inspected':sources,'supported_clause':clause,'boundary':boundary,'verified_status':'verified','bibtex_source_url':source or a['url'],'notes':notes or [],'bibtex_type':kind,'bibtex_fields':bfields}
 items.append(item)

add('brohan2023rt1','2212.06817',
 'RT-1 studies transformer policies trained on diverse multitask robot demonstrations for scalable real-world control.',
 'Cite for policy scaling and tokenized control; it does not validate AcrossWAM2 backbone interchangeability or its custom LIBERO controls.',
 source='https://roboticsproceedings.org/rss19/p025.html',venue='Robotics: Science and Systems (RSS), 2023',doi='10.15607/RSS.2023.XIX.025',kind='inproceedings',
 notes=['Official RSS full author names supersede arXiv variants Alex Herzog / Michael Ryoo / Pannag Sanketi / Quan Vuong.'])
add('driess2023palme','2303.03378',
 'PaLM-E grounds language models in embodied observations by injecting visual and continuous sensor representations into multimodal sequences.',
 'Embodied reasoning and planning are not equivalent to the continuous low-level action policy studied here.',
 source='https://proceedings.mlr.press/v202/driess23a.html',venue='International Conference on Machine Learning (ICML), 2023',kind='inproceedings')
add('openx2023','2310.08864',
 'Open X-Embodiment standardizes heterogeneous multi-robot demonstration data and studies positive transfer with RT-X generalist policies.',
 'Data-level cross-embodiment learning does not establish tested VLM-family interchangeability in AcrossWAM2.',
 source='https://robotics-transformer-x.github.io/',venue='IEEE International Conference on Robotics and Automation (ICRA), 2024',doi='10.1109/ICRA57147.2024.10611477',kind='inproceedings',
 notes=['Existing key retained but final publication year is 2024. DOI metadata lists 279 individual authors; complete list retained here and in vla_candidates.bib. arXiv has a different later author list; do not mix versions.', 'Publisher DOI title appends an Open X-Embodiment Collaboration footnote; cleaned to the canonical article title.', 'Corporate attribution {Open X-Embodiment Collaboration} is used on the manuscript/project, but a separate optional corporate-author BibTeX variant is provided for editorial choice.'])
add('chi2025diffusionpolicy','2303.04137',
 'Diffusion Policy models conditional action-sequence distributions with iterative denoising and executes them using receding-horizon control.',
 'Use methodological context only. The expanded IJRR 2025 article and original RSS 2023 paper have different author lists and task totals; benchmark numbers must not be mixed.',
 source='https://journals.sagepub.com/doi/10.1177/02783649241273668',venue='The International Journal of Robotics Research, 44(10–11):1684–1704, 2025',doi='10.1177/02783649241273668',kind='article',
 notes=['Chosen version is the final IJRR expanded article: eight authors including Russ Tedrake. Print year 2025; first online 2024-10-11. Original RSS 2023 DOI 10.15607/RSS.2023.XIX.026 lists seven authors in a different order.'])
add('kim2025openvlaoft','2502.19645',
 'OpenVLA-OFT shows that parallel decoding, action chunking, continuous representations and an L1 objective materially affect VLA fine-tuning speed and success.',
 'Its reported LIBERO suite averages use a different protocol and training recipe; they are background context, not direct comparators to AcrossWAM2 custom matched controls.',
 source='https://roboticsproceedings.org/rss21/p017.html',venue='Robotics: Science and Systems (RSS), 2025',doi='10.15607/RSS.2025.XXI.017',kind='inproceedings',
 notes=['Existing author list Moo Jin Kim / Chelsea Finn / Percy Liang is correct. Existing title incorrectly prepends OpenVLA-OFT:, which is not part of the official title.', 'Crossref truncates Moo Jin to Moo; official RSS BibTeX and arXiv restore the full given name.'])
add('black2025pi05','2504.16054',
 'pi0.5 combines heterogeneous robot, web and semantic-subtask data to study open-world manipulation generalization.',
 'New-home real-world generalization is outside the evidence established by AcrossWAM2 matched LIBERO experiments.',
 source='https://proceedings.mlr.press/v305/black25a.html',venue='Conference on Robot Learning (CoRL), PMLR 305:17–40, 2025',kind='inproceedings',
 notes=['Final PMLR metadata uses 35 individual authors without the Physical Intelligence group author that leads the arXiv record.', 'PMLR gives Michael Robert Equi rather than arXiv Michael Equi; final version retained. Brian Ichters name casing normalized with arXiv corroboration.'])
add('liu2025rdt1b','2410.07864',
 'RDT-1B combines a diffusion transformer with a physically interpretable unified action space for multi-robot pretraining and bimanual manipulation.',
 'Its embodiment/action-space unification is distinct from swapping VLM adapters, and its real-robot scores are not directly comparable to this manuscript.',
 source='https://proceedings.iclr.cc/paper_files/paper/2025/hash/49f80e4d2471ad4f2edf4f5f1ab62339-Abstract-Conference.html',venue='International Conference on Learning Representations (ICLR), 2025',kind='inproceedings',fields={'booktitle':'International Conference on Learning Representations','year':'2025'})
add('jiang2023vima','2210.03094',
 'VIMA expresses diverse manipulation goals with interleaved text and image prompts and predicts actions autoregressively.',
 'Prompt unification is not evidence for world-feature prediction or closed-loop superiority in AcrossWAM2.',
 source='https://proceedings.mlr.press/v202/jiang23b.html',venue='International Conference on Machine Learning (ICML), 2023',kind='inproceedings',
 notes=['Final ICML title is VIMA: Robot Manipulation with Multimodal Prompts; the arXiv title adds General. Final title used.'])
add('li2024roboflamingo','2311.01378',
 'RoboFlamingo adapts a pretrained vision-language model using an explicit policy head that models observation history.',
 'A separated policy head is prior architectural context, not proof of adapter conformance or world-model utility.',
 source='https://proceedings.iclr.cc/paper_files/paper/2024/hash/71639c317fb0bf398835627b4418693e-Abstract-Conference.html',venue='International Conference on Learning Representations (ICLR), 2024',kind='inproceedings',fields={'booktitle':'International Conference on Learning Representations','year':'2024'})
add('shukor2025smolvla','2506.01844',
 'SmolVLA studies compact VLM-conditioned action experts, affordable community robot data and asynchronous chunked execution.',
 'Parameter efficiency and asynchronous control measurements depend on hardware/protocol and cannot establish AcrossWAM2 efficiency gains.',
 source='https://huggingface.co/blog/smolvla',venue='arXiv preprint arXiv:2506.01844, 2025',kind='misc',
 notes=['No final conference venue verified; retain arXiv status.'])
add('wen2025tinyvla','2409.12514',
 'TinyVLA attaches a diffusion action decoder to compact pretrained multimodal backbones for data-efficient policy adaptation.',
 'Its speed and data-efficiency results use its own robot setups and do not validate cross-family performance for AcrossWAM2.',
 source='https://doi.org/10.1109/LRA.2025.3544909',venue='IEEE Robotics and Automation Letters, 10(4):3988–3995, 2025',doi='10.1109/LRA.2025.3544909',kind='article',
 notes=['IEEE/Crossref final title uses Toward rather than arXiv Towards.', 'Final journal record has 13 authors, adding Zhibin Tang after Minjie Zhu; arXiv has only 12 authors. Final record used.', 'IEEE browser page presented bot verification; structured publisher-deposited Crossref DOI metadata verified title, full author order, volume, issue and pages.'])
add('pertsch2025fast','2501.09747',
 'FAST compresses continuous action sequences using frequency-space tokenization for autoregressive vision-language-action policies.',
 'This supports the distinction between discrete action tokenization and continuous action experts; it does not establish a controlled performance ranking here.',
 source='https://roboticsproceedings.org/rss21/p012.html',venue='Robotics: Science and Systems (RSS), 2025',doi='10.15607/RSS.2025.XXI.012',kind='inproceedings')

# Correct years inferred from final proceedings instead of the preprint submission year.
for it in items:
 if it['bibkey']=='liu2025rdt1b':it['year']=2025
 if it['bibkey']=='li2024roboflamingo':it['year']=2024
 it['bibtex_fields']['year']=str(it['year'])
 it['author_count']=len(it['authors'])
 it['checked_date']='2026-10-30'

def bib(item):
 f=item['bibtex_fields']
 accents={'ã':r'{\~a}','é':r"{\'e}",'í':r"{\'i}",'ö':r'{\"o}','ü':r'{\"u}','’':"'"}
 def tex(s):
  for char,escaped in accents.items():s=s.replace(char,escaped)
  return s
 return '@'+item['bibtex_type']+'{'+item['bibkey']+',\n'+',\n'.join('  '+k+' = {'+('{'+tex(v)+'}' if k=='title' else tex(v))+'}' for k,v in f.items())+'\n}\n'
(P/'vla_candidates.json').write_text(json.dumps(items,indent=2,ensure_ascii=False)+'\n')
(P/'vla_candidates.bib').write_text('% Verified VLA/action-policy candidates. Final publisher versions preferred.\n\n'+'\n'.join(bib(x) for x in items))
oxe=next(x for x in items if x['bibkey']=='openx2023')
corp=json.loads(json.dumps(oxe));corp['bibtex_fields']['author']='{Open X-Embodiment Collaboration}'
(P/'vla_oxe_corporate_variant.bib').write_text('% Optional group-author rendering; the full 279-author final list is preserved in vla_candidates.json/.bib.\n'+bib(corp))
print('Wrote',len(items),'verified items')
for it in items:print(it['bibkey'],it['year'],it['author_count'],it['title'],it['doi'] or 'no DOI')

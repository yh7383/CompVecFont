import argparse
import json

def main():
    parser=argparse.ArgumentParser(description='TTF component decomposition and component SVG generation')
    subs=parser.add_subparsers(dest='command',required=True)
    p=subs.add_parser('export-font');p.add_argument('--font',required=True);p.add_argument('--characters',required=True);p.add_argument('--output',required=True);p.add_argument('--font-index',type=int,default=0);p.add_argument('--padding',type=int,default=16)
    p=subs.add_parser('segment');p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--model',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--templates');p.add_argument('--prob-fields');p.add_argument('--confidence',type=float,default=.25)
    p=subs.add_parser('vectorize');p.add_argument('--masks',required=True);p.add_argument('--output',required=True)
    p=subs.add_parser('generate');p.add_argument('--config',required=True)
    args=parser.parse_args()
    if args.command=='export-font':
        from .fonts import export_font,read_characters
        print(json.dumps(export_font(args.font,read_characters(args.characters),args.output,args.font_index,args.padding),ensure_ascii=False,indent=2))
    elif args.command=='segment':
        from .splitting import segment
        segment(args.input,args.output,args.model,args.device,args.templates,args.prob_fields,args.confidence)
    elif args.command=='vectorize':
        from .splitting import vectorize
        vectorize(args.masks,args.output)
    else:
        from .generation import generate
        generate(args.config)

if __name__=='__main__':main()

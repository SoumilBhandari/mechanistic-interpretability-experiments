/* centred bootstrap AUC: x,y I*J*P ; s B*I shifts subtracted from item i (both qualities); wi B*I; wc B*J */
void cauc(const float*x,const float*y,const float*s,const double*wi,const double*wc,int I,int J,int P,int B,double*out){
 #define MAXN 512
 for(int b=0;b<B;b++){double tot=0,wj=0,si=0;for(int i=0;i<I;i++)si+=wi[b*I+i];
  for(int g=0;g<J;g++){double w=wc[b*J+g];if(w==0)continue;wj+=w;
   float yy[MAXN],ww[MAXN];int n=0;
   for(int j=0;j<I;j++){float a=wi[b*I+j];if(a==0)continue;for(int p=0;p<P;p++){yy[n]=y[(j*J+g)*P+p]-s[b*I+j];ww[n++]=a;}}
   double acc=0;
   for(int i=0;i<I;i++){double a=wi[b*I+i];if(a==0)continue;for(int p=0;p<P;p++){float v=x[(i*J+g)*P+p]-s[b*I+i];float c=0;
     for(int k=0;k<n;k++)c+=ww[k]*((v>yy[k])+0.5f*(v==yy[k]));acc+=a*c;}}
   tot+=w*acc/(si*si*P*P);}
  out[b]=tot/wj;}
}
